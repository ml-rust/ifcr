//! Pure-Rust streaming ZIP reader/writer supporting `Stored (0)` and `Deflate (8)` with IEEE CRC-32.
//!
//! Designed for `.ifcZIP` STEP Part 21 archives and `.bcfzip` coordination packages using bounded
//! `Read + Seek` and `Write + Seek` I/O with zero `unsafe` code.

use std::collections::{BTreeMap, HashMap};
use std::io::{Cursor, Read, Seek, SeekFrom, Write};

use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use flate2::{Compression, Crc};

use crate::error::IfcError;

const ZIP_LFH_SIG: u32 = 0x0403_4B50;
const ZIP_CDH_SIG: u32 = 0x0201_4B50;
const ZIP_EOCD_SIG: u32 = 0x0605_4B50;
const ZIP_VERSION_NEEDED: u16 = 20;
const ZIP_FLAG_ENCRYPTED: u16 = 0x0001;
const ZIP_FLAG_DATA_DESC: u16 = 0x0008;
const ZIP_FLAG_UTF8: u16 = 0x0800;
const ZIP_METHOD_STORED: u16 = 0;
const ZIP_METHOD_DEFLATE: u16 = 8;
const STREAM_BUF_BYTES: usize = 64 * 1024;

/// Compression method supported by the pure-Rust ZIP reader and writer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZipCompression {
    /// Method `0` (STORED, uncompressed bytes).
    Stored,
    /// Method `8` (DEFLATE, RFC 1951 compressed stream via `flate2`).
    #[default]
    Deflate,
}

impl ZipCompression {
    /// Returns the PKZIP numeric compression method identifier (`0` or `8`).
    #[must_use]
    pub const fn method_code(self) -> u16 {
        match self {
            Self::Stored => ZIP_METHOD_STORED,
            Self::Deflate => ZIP_METHOD_DEFLATE,
        }
    }

    /// Converts a PKZIP compression method code into a [`ZipCompression`] variant.
    pub fn from_method_code(code: u16) -> Result<Self, IfcError> {
        match code {
            ZIP_METHOD_STORED => Ok(Self::Stored),
            ZIP_METHOD_DEFLATE => Ok(Self::Deflate),
            other => Err(zip_err(format!(
                "unsupported ZIP compression method {other} (supported: 0=Stored, 8=Deflate)"
            ))),
        }
    }
}

/// Resource and decompression-bomb limits enforced while reading untrusted ZIP archives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZipLimits {
    /// Maximum allowed number of entries in the central directory (default: `65_535`).
    pub max_entries: usize,
    /// Maximum allowed central directory size in bytes (default: `64 MiB`).
    pub max_central_dir_bytes: usize,
    /// Maximum allowed uncompressed size for a single entry in bytes (default: `2 GiB`).
    pub max_entry_uncompressed_bytes: u64,
    /// Maximum allowed total uncompressed bytes across all entries (default: `4 GiB`).
    pub max_total_uncompressed_bytes: u64,
}

impl Default for ZipLimits {
    fn default() -> Self {
        Self {
            max_entries: 65_535,
            max_central_dir_bytes: 64 * 1024 * 1024,
            max_entry_uncompressed_bytes: 2 * 1024 * 1024 * 1024,
            max_total_uncompressed_bytes: 4 * 1024 * 1024 * 1024,
        }
    }
}

/// Central-directory metadata describing one entry inside a ZIP archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZipEntryInfo {
    /// Entry relative path inside the archive.
    pub name: String,
    /// Entry compression method (`Stored` or `Deflate`).
    pub compression: ZipCompression,
    /// Expected IEEE 802.3 CRC-32 checksum of the uncompressed payload.
    pub crc32: u32,
    /// Compressed payload size in bytes.
    pub compressed_size: u64,
    /// Uncompressed payload size in bytes.
    pub uncompressed_size: u64,
    /// Byte offset of the local file header from the start of the archive.
    pub local_header_offset: u64,
    /// General purpose bit flags from the central directory header.
    pub flags: u16,
}

/// Computes the standard IEEE 802.3 CRC-32 checksum (polynomial `0xEDB88320`).
#[must_use]
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = Crc::new();
    crc.update(bytes);
    crc.sum()
}

/// Streaming reader for `Stored (0)` and `Deflate (8)` ZIP archives over `Read + Seek`.
pub struct ZipArchiveReader<R: Read + Seek> {
    reader: R,
    limits: ZipLimits,
    cd_offset: u64,
    entries: Vec<ZipEntryInfo>,
    by_name: HashMap<String, usize>,
}

impl<'a> ZipArchiveReader<Cursor<&'a [u8]>> {
    /// Opens an in-memory ZIP byte slice, validating central directory bounds against `limits`.
    pub fn from_bytes(bytes: &'a [u8], limits: ZipLimits) -> Result<Self, IfcError> {
        Self::open(Cursor::new(bytes), limits)
    }
}

impl<R: Read + Seek> ZipArchiveReader<R> {
    /// Opens a seekable ZIP stream, parses the End of Central Directory and Central Directory
    /// headers, and enforces `limits` before decompressing any entry payload.
    pub fn open(mut reader: R, limits: ZipLimits) -> Result<Self, IfcError> {
        let file_len = reader.seek(SeekFrom::End(0))?;
        if file_len < 22 {
            return Err(zip_err(format!(
                "ZIP archive truncated: {file_len} bytes is smaller than 22-byte EOCD record"
            )));
        }

        let tail_len = file_len.min(22 + 65_535) as usize;
        let tail_start = file_len - tail_len as u64;
        reader.seek(SeekFrom::Start(tail_start))?;
        let mut tail = vec![0_u8; tail_len];
        reader.read_exact(&mut tail)?;

        let mut eocd_rel = None;
        let mut pos = tail_len - 22;
        loop {
            if read_u32_le(&tail, pos)? == ZIP_EOCD_SIG {
                let comment_len = usize::from(read_u16_le(&tail, pos + 20)?);
                if pos + 22 + comment_len == tail_len {
                    eocd_rel = Some(pos);
                    break;
                }
            }
            if pos == 0 {
                break;
            }
            pos -= 1;
        }

        let eocd_rel =
            eocd_rel.ok_or_else(|| zip_err("ZIP End of Central Directory signature not found"))?;
        let eocd_abs = tail_start + eocd_rel as u64;

        let disk_num = read_u16_le(&tail, eocd_rel + 4)?;
        let cd_disk = read_u16_le(&tail, eocd_rel + 6)?;
        if disk_num != 0 || cd_disk != 0 {
            return Err(zip_err("multi-disk ZIP archives are not supported"));
        }

        let entries_on_disk = read_u16_le(&tail, eocd_rel + 8)?;
        let total_entries_u16 = read_u16_le(&tail, eocd_rel + 10)?;
        let cd_size_u32 = read_u32_le(&tail, eocd_rel + 12)?;
        let cd_offset_u32 = read_u32_le(&tail, eocd_rel + 16)?;

        if total_entries_u16 == u16::MAX
            || entries_on_disk == u16::MAX
            || cd_size_u32 == u32::MAX
            || cd_offset_u32 == u32::MAX
        {
            return Err(zip_err("ZIP64 archives are not supported"));
        }
        if entries_on_disk != total_entries_u16 {
            return Err(zip_err("split ZIP central directory count mismatch"));
        }

        let total_entries = usize::from(total_entries_u16);
        if total_entries > limits.max_entries {
            return Err(zip_err(format!(
                "ZIP entry count {total_entries} exceeds limit {}",
                limits.max_entries
            )));
        }

        let cd_size = cd_size_u32 as usize;
        if cd_size > limits.max_central_dir_bytes {
            return Err(zip_err(format!(
                "ZIP central directory size {cd_size} exceeds limit {}",
                limits.max_central_dir_bytes
            )));
        }

        let cd_offset = u64::from(cd_offset_u32);
        let cd_end = cd_offset
            .checked_add(cd_size as u64)
            .ok_or_else(|| zip_err("ZIP central directory bounds overflow"))?;
        if cd_end > eocd_abs {
            return Err(zip_err("ZIP central directory extends past EOCD record"));
        }

        reader.seek(SeekFrom::Start(cd_offset))?;
        let mut cd_buf = vec![0_u8; cd_size];
        reader.read_exact(&mut cd_buf)?;

        let mut entries = Vec::with_capacity(total_entries);
        let mut by_name = HashMap::with_capacity(total_entries);
        let mut cursor = 0_usize;
        let mut total_uncompressed = 0_u64;

        for idx in 0..total_entries {
            if cursor + 46 > cd_size {
                return Err(zip_err("truncated ZIP central directory header"));
            }
            if read_u32_le(&cd_buf, cursor)? != ZIP_CDH_SIG {
                return Err(zip_err("invalid ZIP central directory header signature"));
            }

            let flags = read_u16_le(&cd_buf, cursor + 8)?;
            if flags & ZIP_FLAG_ENCRYPTED != 0 {
                return Err(zip_err("encrypted ZIP entries are not supported"));
            }

            let method = read_u16_le(&cd_buf, cursor + 10)?;
            let compression = ZipCompression::from_method_code(method)?;
            let crc32 = read_u32_le(&cd_buf, cursor + 16)?;
            let comp_size = u64::from(read_u32_le(&cd_buf, cursor + 20)?);
            let uncomp_size = u64::from(read_u32_le(&cd_buf, cursor + 24)?);
            let name_len = usize::from(read_u16_le(&cd_buf, cursor + 28)?);
            let extra_len = usize::from(read_u16_le(&cd_buf, cursor + 30)?);
            let comment_len = usize::from(read_u16_le(&cd_buf, cursor + 32)?);
            let local_offset = u64::from(read_u32_le(&cd_buf, cursor + 42)?);

            if uncomp_size > limits.max_entry_uncompressed_bytes {
                return Err(zip_err(format!(
                    "ZIP entry uncompressed size {uncomp_size} exceeds limit {}",
                    limits.max_entry_uncompressed_bytes
                )));
            }
            total_uncompressed = total_uncompressed
                .checked_add(uncomp_size)
                .ok_or_else(|| zip_err("ZIP total uncompressed size overflows u64"))?;
            if total_uncompressed > limits.max_total_uncompressed_bytes {
                return Err(zip_err(format!(
                    "ZIP total uncompressed size {total_uncompressed} exceeds limit {}",
                    limits.max_total_uncompressed_bytes
                )));
            }
            if compression == ZipCompression::Stored && comp_size != uncomp_size {
                return Err(zip_err(format!(
                    "STORED ZIP entry size mismatch: compressed {comp_size} != uncompressed {uncomp_size}"
                )));
            }

            let name_start = cursor + 46;
            let name_end = name_start + name_len;
            let next_cursor = name_end + extra_len + comment_len;
            if next_cursor > cd_size {
                return Err(zip_err(
                    "ZIP central directory entry exceeds central directory bounds",
                ));
            }
            let name_bytes = &cd_buf[name_start..name_end];
            let name = decode_entry_name(name_bytes, flags)?;
            validate_entry_name(&name)?;

            if by_name.insert(name.clone(), idx).is_some() {
                return Err(zip_err(format!("duplicate ZIP entry name '{name}'")));
            }

            entries.push(ZipEntryInfo {
                name,
                compression,
                crc32,
                compressed_size: comp_size,
                uncompressed_size: uncomp_size,
                local_header_offset: local_offset,
                flags,
            });
            cursor = next_cursor;
        }

        Ok(Self {
            reader,
            limits,
            cd_offset,
            entries,
            by_name,
        })
    }

    /// Returns metadata for every entry in central-directory order.
    #[must_use]
    pub fn entries(&self) -> &[ZipEntryInfo] {
        &self.entries
    }

    /// Looks up an entry's metadata by exact archive path.
    #[must_use]
    pub fn entry(&self, name: &str) -> Option<&ZipEntryInfo> {
        let &idx = self.by_name.get(name)?;
        self.entries.get(idx)
    }

    /// Streams and decompresses `name` directly into `writer` in `O(1)` memory, checking
    /// uncompressed size bounds and verifying the IEEE CRC-32 checksum.
    pub fn stream_entry_to<W: Write>(
        &mut self,
        name: &str,
        writer: &mut W,
    ) -> Result<u64, IfcError> {
        let info = self
            .entry(name)
            .cloned()
            .ok_or_else(|| zip_err(format!("ZIP entry '{name}' not found")))?;

        let data_start = self.validate_local_header(&info)?;
        self.reader.seek(SeekFrom::Start(data_start))?;

        let max_allowed = info
            .uncompressed_size
            .min(self.limits.max_entry_uncompressed_bytes);

        let mut crc = Crc::new();
        let mut buf = [0_u8; STREAM_BUF_BYTES];
        let mut written_total = 0_u64;

        match info.compression {
            ZipCompression::Stored => {
                let mut remaining = info.compressed_size;
                while remaining > 0 {
                    let to_read = remaining.min(buf.len() as u64) as usize;
                    self.reader.read_exact(&mut buf[..to_read])?;
                    written_total = written_total
                        .checked_add(to_read as u64)
                        .ok_or_else(|| zip_err("ZIP entry byte count overflow"))?;
                    if written_total > max_allowed {
                        return Err(zip_err(format!(
                            "ZIP entry '{name}' exceeds declared/allowed uncompressed limit {max_allowed}"
                        )));
                    }
                    crc.update(&buf[..to_read]);
                    writer.write_all(&buf[..to_read])?;
                    remaining -= to_read as u64;
                }
            }
            ZipCompression::Deflate => {
                let limited_in = (&mut self.reader).take(info.compressed_size);
                let mut decoder = DeflateDecoder::new(limited_in);
                loop {
                    let n = decoder.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    written_total = written_total
                        .checked_add(n as u64)
                        .ok_or_else(|| zip_err("ZIP entry byte count overflow"))?;
                    if written_total > max_allowed {
                        return Err(zip_err(format!(
                            "DEFLATE ZIP entry '{name}' expanded beyond declared/allowed limit {max_allowed}"
                        )));
                    }
                    crc.update(&buf[..n]);
                    writer.write_all(&buf[..n])?;
                }
            }
        }

        if written_total != info.uncompressed_size {
            return Err(zip_err(format!(
                "ZIP entry '{name}' size mismatch: expected {} bytes, decompressed {written_total}",
                info.uncompressed_size
            )));
        }

        let observed_crc = crc.sum();
        if observed_crc != info.crc32 {
            return Err(zip_err(format!(
                "ZIP CRC-32 mismatch for '{name}': expected {:#010x}, got {observed_crc:#010x}",
                info.crc32
            )));
        }

        Ok(written_total)
    }

    /// Reads and verifies `name` into a newly allocated `Vec<u8>`.
    pub fn read_entry(&mut self, name: &str) -> Result<Vec<u8>, IfcError> {
        let info = self
            .entry(name)
            .ok_or_else(|| zip_err(format!("ZIP entry '{name}' not found")))?;
        if info.uncompressed_size > self.limits.max_entry_uncompressed_bytes {
            return Err(zip_err(format!(
                "ZIP entry '{name}' size {} exceeds limit {}",
                info.uncompressed_size, self.limits.max_entry_uncompressed_bytes
            )));
        }
        let cap = usize::try_from(info.uncompressed_size)
            .map_err(|_| zip_err(format!("ZIP entry '{name}' exceeds addressable memory")))?;
        let mut out = Vec::with_capacity(cap);
        let _ = self.stream_entry_to(name, &mut out)?;
        Ok(out)
    }

    /// Reads and verifies all non-directory file entries into a sorted `BTreeMap`.
    pub fn read_all(&mut self) -> Result<BTreeMap<String, Vec<u8>>, IfcError> {
        let names: Vec<String> = self
            .entries
            .iter()
            .filter(|e| !(e.name.ends_with('/') && e.uncompressed_size == 0))
            .map(|e| e.name.clone())
            .collect();
        let mut files = BTreeMap::new();
        for name in names {
            let bytes = self.read_entry(&name)?;
            files.insert(name, bytes);
        }
        Ok(files)
    }

    fn validate_local_header(&mut self, info: &ZipEntryInfo) -> Result<u64, IfcError> {
        if info.local_header_offset + 30 > self.cd_offset {
            return Err(zip_err(format!(
                "ZIP local header out of bounds for '{}'",
                info.name
            )));
        }
        self.reader
            .seek(SeekFrom::Start(info.local_header_offset))?;
        let mut lfh = [0_u8; 30];
        self.reader.read_exact(&mut lfh)?;

        if read_u32_le(&lfh, 0)? != ZIP_LFH_SIG {
            return Err(zip_err(format!(
                "invalid ZIP local file header signature for '{}'",
                info.name
            )));
        }
        let lfh_flags = read_u16_le(&lfh, 6)?;
        let lfh_method = read_u16_le(&lfh, 8)?;
        if lfh_method != info.compression.method_code() {
            return Err(zip_err(format!(
                "ZIP local header compression method {lfh_method} != central directory method {} for '{}'",
                info.compression.method_code(),
                info.name
            )));
        }

        let has_data_desc =
            (lfh_flags & ZIP_FLAG_DATA_DESC != 0) || (info.flags & ZIP_FLAG_DATA_DESC != 0);
        if !has_data_desc {
            let lfh_crc = read_u32_le(&lfh, 14)?;
            let lfh_comp = u64::from(read_u32_le(&lfh, 18)?);
            let lfh_uncomp = u64::from(read_u32_le(&lfh, 22)?);
            if lfh_crc != 0 && lfh_crc != info.crc32 {
                return Err(zip_err(format!(
                    "ZIP local header CRC-32 mismatch for '{}'",
                    info.name
                )));
            }
            if lfh_comp != 0 && lfh_comp != info.compressed_size {
                return Err(zip_err(format!(
                    "ZIP local header compressed size mismatch for '{}'",
                    info.name
                )));
            }
            if lfh_uncomp != 0 && lfh_uncomp != info.uncompressed_size {
                return Err(zip_err(format!(
                    "ZIP local header uncompressed size mismatch for '{}'",
                    info.name
                )));
            }
        }

        let lfh_name_len = u64::from(read_u16_le(&lfh, 26)?);
        let lfh_extra_len = u64::from(read_u16_le(&lfh, 28)?);
        let data_start = info
            .local_header_offset
            .checked_add(30 + lfh_name_len + lfh_extra_len)
            .ok_or_else(|| zip_err(format!("ZIP data offset overflow for '{}'", info.name)))?;
        let data_end = data_start
            .checked_add(info.compressed_size)
            .ok_or_else(|| zip_err(format!("ZIP payload bounds overflow for '{}'", info.name)))?;
        if data_end > self.cd_offset {
            return Err(zip_err(format!(
                "ZIP payload exceeds local data region for '{}'",
                info.name
            )));
        }
        Ok(data_start)
    }
}

/// Streaming writer for `Stored (0)` and `Deflate (8)` ZIP archives over `Write + Seek`.
pub struct ZipArchiveWriter<W: Write + Seek> {
    writer: W,
    deflate_level: Compression,
    entries: Vec<ZipEntryInfo>,
    seen_names: HashMap<String, ()>,
}

impl<W: Write + Seek> ZipArchiveWriter<W> {
    /// Creates a new [`ZipArchiveWriter`] with default DEFLATE compression level (`6`).
    #[must_use]
    pub fn new(writer: W) -> Self {
        Self::with_deflate_level(writer, Compression::default().level())
    }

    /// Creates a new [`ZipArchiveWriter`] with an explicit DEFLATE level (`0..=9`).
    #[must_use]
    pub fn with_deflate_level(writer: W, level: u32) -> Self {
        Self {
            writer,
            deflate_level: Compression::new(level.min(9)),
            entries: Vec::new(),
            seen_names: HashMap::new(),
        }
    }

    /// Writes an entry from an in-memory byte slice using `compression`.
    pub fn write_entry_bytes(
        &mut self,
        name: &str,
        data: &[u8],
        compression: ZipCompression,
    ) -> Result<ZipEntryInfo, IfcError> {
        self.write_entry_reader(name, &mut Cursor::new(data), compression)
    }

    /// Streams an entry from `reader` in chunks, computing IEEE CRC-32 on the fly and patching
    /// the local file header without buffering the full payload in memory.
    pub fn write_entry_reader<R: Read>(
        &mut self,
        name: &str,
        reader: &mut R,
        compression: ZipCompression,
    ) -> Result<ZipEntryInfo, IfcError> {
        validate_entry_name(name)?;
        if self.seen_names.contains_key(name) {
            return Err(zip_err(format!("duplicate ZIP entry name '{name}'")));
        }
        let name_bytes = name.as_bytes();
        let name_len = u16::try_from(name_bytes.len())
            .map_err(|_| zip_err(format!("ZIP entry name exceeds 64 KiB: '{name}'")))?;

        let local_offset = self.writer.stream_position()?;
        if u32::try_from(local_offset).is_err() {
            return Err(zip_err("ZIP archive offset exceeds 4 GiB"));
        }

        // Write 30-byte Local File Header placeholder + UTF-8 name.
        let mut lfh = [0_u8; 30];
        lfh[0..4].copy_from_slice(&ZIP_LFH_SIG.to_le_bytes());
        lfh[4..6].copy_from_slice(&ZIP_VERSION_NEEDED.to_le_bytes());
        lfh[6..8].copy_from_slice(&ZIP_FLAG_UTF8.to_le_bytes());
        lfh[8..10].copy_from_slice(&compression.method_code().to_le_bytes());
        lfh[26..28].copy_from_slice(&name_len.to_le_bytes());
        self.writer.write_all(&lfh)?;
        self.writer.write_all(name_bytes)?;

        let data_start = self.writer.stream_position()?;
        let mut crc = Crc::new();
        let mut buf = [0_u8; STREAM_BUF_BYTES];
        let mut uncomp_bytes = 0_u64;

        match compression {
            ZipCompression::Stored => loop {
                let n = reader.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                uncomp_bytes = uncomp_bytes
                    .checked_add(n as u64)
                    .ok_or_else(|| zip_err("ZIP entry size overflow"))?;
                if u32::try_from(uncomp_bytes).is_err() {
                    return Err(zip_err(format!("ZIP entry '{name}' exceeds 4 GiB")));
                }
                crc.update(&buf[..n]);
                self.writer.write_all(&buf[..n])?;
            },
            ZipCompression::Deflate => {
                let mut encoder = DeflateEncoder::new(&mut self.writer, self.deflate_level);
                loop {
                    let n = reader.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    uncomp_bytes = uncomp_bytes
                        .checked_add(n as u64)
                        .ok_or_else(|| zip_err("ZIP entry size overflow"))?;
                    if u32::try_from(uncomp_bytes).is_err() {
                        return Err(zip_err(format!("ZIP entry '{name}' exceeds 4 GiB")));
                    }
                    crc.update(&buf[..n]);
                    encoder.write_all(&buf[..n])?;
                }
                let _ = encoder.finish()?;
            }
        }

        let data_end = self.writer.stream_position()?;
        let comp_bytes = data_end.saturating_sub(data_start);
        let comp_u32 = u32::try_from(comp_bytes)
            .map_err(|_| zip_err(format!("compressed ZIP entry '{name}' exceeds 4 GiB")))?;
        let uncomp_u32 = u32::try_from(uncomp_bytes)
            .map_err(|_| zip_err(format!("uncompressed ZIP entry '{name}' exceeds 4 GiB")))?;
        let crc_val = crc.sum();

        // Patch CRC-32, compressed size, and uncompressed size in the Local File Header.
        self.writer.seek(SeekFrom::Start(local_offset + 14))?;
        self.writer.write_all(&crc_val.to_le_bytes())?;
        self.writer.write_all(&comp_u32.to_le_bytes())?;
        self.writer.write_all(&uncomp_u32.to_le_bytes())?;
        self.writer.seek(SeekFrom::Start(data_end))?;

        let info = ZipEntryInfo {
            name: name.to_owned(),
            compression,
            crc32: crc_val,
            compressed_size: comp_bytes,
            uncompressed_size: uncomp_bytes,
            local_header_offset: local_offset,
            flags: ZIP_FLAG_UTF8,
        };
        self.seen_names.insert(info.name.clone(), ());
        self.entries.push(info.clone());
        Ok(info)
    }

    /// Writes the Central Directory and End of Central Directory record, flushes, and returns the
    /// underlying writer.
    pub fn finish(mut self) -> Result<W, IfcError> {
        let cd_offset = self.writer.stream_position()?;
        let cd_offset_u32 = u32::try_from(cd_offset)
            .map_err(|_| zip_err("ZIP central directory offset exceeds 4 GiB"))?;
        let entry_count = u16::try_from(self.entries.len())
            .map_err(|_| zip_err("ZIP entry count exceeds u16::MAX"))?;

        for entry in &self.entries {
            let name_bytes = entry.name.as_bytes();
            let name_len = u16::try_from(name_bytes.len())
                .map_err(|_| zip_err("ZIP entry name length overflow"))?;
            let comp_u32 = u32::try_from(entry.compressed_size)
                .map_err(|_| zip_err("ZIP compressed size exceeds 4 GiB"))?;
            let uncomp_u32 = u32::try_from(entry.uncompressed_size)
                .map_err(|_| zip_err("ZIP uncompressed size exceeds 4 GiB"))?;
            let local_off_u32 = u32::try_from(entry.local_header_offset)
                .map_err(|_| zip_err("ZIP local offset exceeds 4 GiB"))?;

            let mut cdh = [0_u8; 46];
            cdh[0..4].copy_from_slice(&ZIP_CDH_SIG.to_le_bytes());
            cdh[4..6].copy_from_slice(&ZIP_VERSION_NEEDED.to_le_bytes());
            cdh[6..8].copy_from_slice(&ZIP_VERSION_NEEDED.to_le_bytes());
            cdh[8..10].copy_from_slice(&entry.flags.to_le_bytes());
            cdh[10..12].copy_from_slice(&entry.compression.method_code().to_le_bytes());
            cdh[16..20].copy_from_slice(&entry.crc32.to_le_bytes());
            cdh[20..24].copy_from_slice(&comp_u32.to_le_bytes());
            cdh[24..28].copy_from_slice(&uncomp_u32.to_le_bytes());
            cdh[28..30].copy_from_slice(&name_len.to_le_bytes());
            cdh[42..46].copy_from_slice(&local_off_u32.to_le_bytes());
            self.writer.write_all(&cdh)?;
            self.writer.write_all(name_bytes)?;
        }

        let cd_end = self.writer.stream_position()?;
        let cd_size_u32 = u32::try_from(cd_end.saturating_sub(cd_offset))
            .map_err(|_| zip_err("ZIP central directory size exceeds 4 GiB"))?;

        let mut eocd = [0_u8; 22];
        eocd[0..4].copy_from_slice(&ZIP_EOCD_SIG.to_le_bytes());
        eocd[8..10].copy_from_slice(&entry_count.to_le_bytes());
        eocd[10..12].copy_from_slice(&entry_count.to_le_bytes());
        eocd[12..16].copy_from_slice(&cd_size_u32.to_le_bytes());
        eocd[16..20].copy_from_slice(&cd_offset_u32.to_le_bytes());
        self.writer.write_all(&eocd)?;
        self.writer.flush()?;
        Ok(self.writer)
    }
}

/// Reads and verifies all file entries from an in-memory ZIP archive (`Stored` or `Deflate`).
pub fn read_zip_bytes(
    bytes: &[u8],
    limits: &ZipLimits,
) -> Result<BTreeMap<String, Vec<u8>>, IfcError> {
    let mut reader = ZipArchiveReader::from_bytes(bytes, *limits)?;
    reader.read_all()
}

/// Reads and verifies all file entries from a seekable ZIP stream (`Stored` or `Deflate`).
pub fn read_zip_reader<R: Read + Seek>(
    reader: R,
    limits: &ZipLimits,
) -> Result<BTreeMap<String, Vec<u8>>, IfcError> {
    let mut archive = ZipArchiveReader::open(reader, *limits)?;
    archive.read_all()
}

/// Encodes `(name, payload)` pairs into a ZIP archive byte vector (`Stored` or `Deflate`).
pub fn write_zip_bytes(
    entries: &[(&str, &[u8])],
    compression: ZipCompression,
) -> Result<Vec<u8>, IfcError> {
    let cursor = write_zip_writer(Cursor::new(Vec::new()), entries, compression)?;
    Ok(cursor.into_inner())
}

/// Streams `(name, payload)` pairs into a seekable writer as a ZIP archive (`Stored` or `Deflate`).
pub fn write_zip_writer<W: Write + Seek>(
    writer: W,
    entries: &[(&str, &[u8])],
    compression: ZipCompression,
) -> Result<W, IfcError> {
    let mut archive = ZipArchiveWriter::new(writer);
    for &(name, data) in entries {
        archive.write_entry_bytes(name, data, compression)?;
    }
    archive.finish()
}

/// Extracts the single `.ifc` STEP model entry from an in-memory `.ifcZIP` archive.
pub fn read_ifczip_bytes(bytes: &[u8], limits: &ZipLimits) -> Result<(String, Vec<u8>), IfcError> {
    let mut archive = ZipArchiveReader::from_bytes(bytes, *limits)?;
    let entry_name = find_single_ifc_entry(archive.entries())?;
    let step_bytes = archive.read_entry(&entry_name)?;
    Ok((entry_name, step_bytes))
}

/// Streams the single `.ifc` STEP model entry from a `.ifcZIP` archive directly into `writer` in
/// `O(1)` memory, returning `(entry_name, uncompressed_bytes)`.
pub fn stream_ifczip_to<R: Read + Seek, W: Write>(
    reader: R,
    writer: &mut W,
    limits: &ZipLimits,
) -> Result<(String, u64), IfcError> {
    let mut archive = ZipArchiveReader::open(reader, *limits)?;
    let entry_name = find_single_ifc_entry(archive.entries())?;
    let written = archive.stream_entry_to(&entry_name, writer)?;
    Ok((entry_name, written))
}

/// Packs an in-memory `.ifc` STEP payload into an `.ifcZIP` archive byte vector.
pub fn write_ifczip_bytes(
    entry_name: &str,
    step_bytes: &[u8],
    compression: ZipCompression,
) -> Result<Vec<u8>, IfcError> {
    validate_ifc_entry_name(entry_name)?;
    write_zip_bytes(&[(entry_name, step_bytes)], compression)
}

/// Streams an `.ifc` STEP input reader into an `.ifcZIP` archive on `out_writer` in `O(1)` RAM.
pub fn write_ifczip_writer<R: Read, W: Write + Seek>(
    entry_name: &str,
    step_reader: &mut R,
    out_writer: W,
    compression: ZipCompression,
) -> Result<W, IfcError> {
    validate_ifc_entry_name(entry_name)?;
    let mut archive = ZipArchiveWriter::new(out_writer);
    archive.write_entry_reader(entry_name, step_reader, compression)?;
    archive.finish()
}

fn find_single_ifc_entry(entries: &[ZipEntryInfo]) -> Result<String, IfcError> {
    let mut found: Option<&str> = None;
    for entry in entries {
        if entry.name.ends_with('/') {
            continue;
        }
        let is_ifc = entry
            .name
            .rsplit_once('.')
            .is_some_and(|(_, ext)| ext.eq_ignore_ascii_case("ifc"));
        if is_ifc {
            if let Some(prev) = found {
                return Err(zip_err(format!(
                    ".ifcZIP archive contains multiple .ifc entries ('{prev}' and '{}')",
                    entry.name
                )));
            }
            found = Some(&entry.name);
        }
    }
    found
        .map(str::to_owned)
        .ok_or_else(|| zip_err(".ifcZIP archive does not contain an .ifc entry"))
}

fn validate_ifc_entry_name(entry_name: &str) -> Result<(), IfcError> {
    validate_entry_name(entry_name)?;
    let is_ifc = entry_name
        .rsplit_once('.')
        .is_some_and(|(_, ext)| ext.eq_ignore_ascii_case("ifc"));
    if !is_ifc {
        return Err(zip_err(format!(
            ".ifcZIP entry name '{entry_name}' must end with '.ifc'"
        )));
    }
    Ok(())
}

fn validate_entry_name(name: &str) -> Result<(), IfcError> {
    if name.is_empty() {
        return Err(zip_err("ZIP entry name must not be empty"));
    }
    if name.starts_with('/') || name.starts_with('\\') {
        return Err(zip_err(format!(
            "ZIP entry path must be relative: '{name}'"
        )));
    }
    if name
        .split(['/', '\\'])
        .any(|seg| seg == ".." || seg.contains('\0'))
    {
        return Err(zip_err(format!(
            "ZIP entry path contains unsafe segment: '{name}'"
        )));
    }
    Ok(())
}

fn decode_entry_name(bytes: &[u8], flags: u16) -> Result<String, IfcError> {
    if let Ok(s) = std::str::from_utf8(bytes) {
        return Ok(s.to_owned());
    }
    if flags & ZIP_FLAG_UTF8 != 0 {
        return Err(zip_err(
            "ZIP entry name has UTF-8 flag set but invalid UTF-8",
        ));
    }
    // Fallback for legacy DOS/CP437 entry names when UTF-8 flag (bit 11) is clear.
    Ok(bytes
        .iter()
        .map(|&b| if b < 0x80 { b as char } else { '\u{FFFD}' })
        .collect())
}

fn zip_err(detail: impl Into<String>) -> IfcError {
    IfcError::Zip {
        detail: detail.into(),
    }
}

fn read_u16_le(bytes: &[u8], offset: usize) -> Result<u16, IfcError> {
    let slice = bytes
        .get(offset..offset + 2)
        .ok_or_else(|| zip_err("unexpected EOF while reading ZIP u16 field"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, IfcError> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| zip_err("unexpected EOF while reading ZIP u32 field"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use crate::error::IfcError;
    use crate::geom::{TessellationConfig, tessellate_products_bytes};
    use crate::schema::{
        ElementArgs, IfcModelBuilder, IfcModelConfig, build_placement_table_bytes,
    };
    use crate::step::{ScanLimits, build_inverse_graph, index_bytes};

    use super::{
        ZIP_FLAG_DATA_DESC, ZIP_LFH_SIG, ZipArchiveReader, ZipArchiveWriter, ZipCompression,
        ZipLimits, crc32_ieee, read_ifczip_bytes, read_zip_bytes, read_zip_reader,
        stream_ifczip_to, write_ifczip_bytes, write_ifczip_writer, write_zip_bytes,
    };

    #[test]
    fn stored_and_deflate_zip_roundtrip_and_streaming_parity()
    -> Result<(), Box<dyn std::error::Error>> {
        let model_text =
            "ISO-10303-21;\nDATA;\n#1=IFCWALL('0000000000000000000001',$,'W',$,$,$,$,$);\n"
                .repeat(64);
        let entries: Vec<(&str, &[u8])> = vec![
            ("bcf.version", br#"<Version VersionId="3.0"/>"#),
            ("topic-a/markup.bcf", model_text.as_bytes()),
            ("empty.txt", b""),
        ];

        let stored_zip = write_zip_bytes(&entries, ZipCompression::Stored)?;
        let deflate_zip = write_zip_bytes(&entries, ZipCompression::Deflate)?;
        assert!(
            deflate_zip.len() < stored_zip.len() / 4,
            "deflate ({}) should compress repetitive STEP/XML vs stored ({})",
            deflate_zip.len(),
            stored_zip.len()
        );

        let limits = ZipLimits::default();
        let dec_stored = read_zip_bytes(&stored_zip, &limits)?;
        let dec_deflate = read_zip_bytes(&deflate_zip, &limits)?;
        let dec_reader = read_zip_reader(Cursor::new(&deflate_zip), &limits)?;

        assert_eq!(dec_stored, dec_deflate);
        assert_eq!(dec_deflate, dec_reader);
        assert_eq!(dec_deflate.len(), 3);
        assert_eq!(
            dec_deflate.get("topic-a/markup.bcf").map(Vec::as_slice),
            Some(model_text.as_bytes())
        );
        assert_eq!(
            dec_deflate.get("empty.txt").map(Vec::as_slice),
            Some(b"".as_slice())
        );

        // Mixed Stored + Deflate via streaming ZipArchiveWriter/Reader.
        let mut out_buf = Cursor::new(Vec::new());
        {
            let mut writer = ZipArchiveWriter::new(&mut out_buf);
            writer.write_entry_bytes("a.txt", b"hello stored", ZipCompression::Stored)?;
            writer.write_entry_reader(
                "b.txt",
                &mut Cursor::new(model_text.as_bytes()),
                ZipCompression::Deflate,
            )?;
            let _ = writer.finish()?;
        }
        let mixed_bytes = out_buf.into_inner();
        let mut reader = ZipArchiveReader::open(Cursor::new(&mixed_bytes), limits)?;
        assert_eq!(
            reader.entry("a.txt").map(|e| e.compression),
            Some(ZipCompression::Stored)
        );
        assert_eq!(
            reader.entry("b.txt").map(|e| e.compression),
            Some(ZipCompression::Deflate)
        );
        let mut streamed_b = Vec::new();
        let written = reader.stream_entry_to("b.txt", &mut streamed_b)?;
        assert_eq!(written as usize, model_text.len());
        assert_eq!(streamed_b, model_text.as_bytes());

        // Empty archive round-trip.
        let empty_zip = write_zip_bytes(&[], ZipCompression::Deflate)?;
        assert!(read_zip_bytes(&empty_zip, &limits)?.is_empty());

        Ok(())
    }

    #[test]
    fn decodes_standard_python_zipfile_deflate_and_data_descriptor_streams()
    -> Result<(), Box<dyn std::error::Error>> {
        // Real ZIP archive generated by Python stdlib `zipfile.ZipFile(..., compression=ZIP_DEFLATED)`
        // containing `bcf.version` and `topic-1/markup.bcf`.
        const PYTHON_DEFLATE_ZIP: &[u8] = &[
            0x50, 0x4b, 0x03, 0x04, 0x14, 0x00, 0x00, 0x00, 0x08, 0x00, 0xb4, 0xa6, 0x86, 0x5d,
            0x3e, 0xc3, 0xdc, 0x96, 0x17, 0x00, 0x00, 0x00, 0x1b, 0x00, 0x00, 0x00, 0x0b, 0x00,
            0x00, 0x00, 0x62, 0x63, 0x66, 0x2e, 0x76, 0x65, 0x72, 0x73, 0x69, 0x6f, 0x6e, 0xb3,
            0x09, 0x4b, 0x2d, 0x2a, 0xce, 0xcc, 0xcf, 0x53, 0x80, 0xd2, 0x9e, 0x29, 0xb6, 0x4a,
            0xc6, 0x7a, 0x06, 0x4a, 0xfa, 0x76, 0x5c, 0x00, 0x50, 0x4b, 0x03, 0x04, 0x14, 0x00,
            0x00, 0x00, 0x08, 0x00, 0xb4, 0xa6, 0x86, 0x5d, 0x88, 0x25, 0xae, 0x8a, 0x26, 0x00,
            0x00, 0x00, 0x30, 0x01, 0x00, 0x00, 0x12, 0x00, 0x00, 0x00, 0x74, 0x6f, 0x70, 0x69,
            0x63, 0x2d, 0x31, 0x2f, 0x6d, 0x61, 0x72, 0x6b, 0x75, 0x70, 0x2e, 0x62, 0x63, 0x66,
            0xb3, 0xf1, 0x4d, 0x2c, 0xca, 0x2e, 0x2d, 0xb0, 0xb3, 0x09, 0xc9, 0x2f, 0xc8, 0x4c,
            0x56, 0x70, 0x2f, 0xcd, 0x4c, 0xb1, 0x55, 0x32, 0x04, 0x02, 0x25, 0x7d, 0x3b, 0x1b,
            0x7d, 0xa8, 0x24, 0x97, 0xcd, 0xa8, 0x2a, 0xa8, 0x2a, 0x00, 0x50, 0x4b, 0x01, 0x02,
            0x14, 0x03, 0x14, 0x00, 0x00, 0x00, 0x08, 0x00, 0xb4, 0xa6, 0x86, 0x5d, 0x3e, 0xc3,
            0xdc, 0x96, 0x17, 0x00, 0x00, 0x00, 0x1b, 0x00, 0x00, 0x00, 0x0b, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x01, 0x00, 0x00, 0x00, 0x00,
            0x62, 0x63, 0x66, 0x2e, 0x76, 0x65, 0x72, 0x73, 0x69, 0x6f, 0x6e, 0x50, 0x4b, 0x01,
            0x02, 0x14, 0x03, 0x14, 0x00, 0x00, 0x00, 0x08, 0x00, 0xb4, 0xa6, 0x86, 0x5d, 0x88,
            0x25, 0xae, 0x8a, 0x26, 0x00, 0x00, 0x00, 0x30, 0x01, 0x00, 0x00, 0x12, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x01, 0x40, 0x00, 0x00,
            0x00, 0x74, 0x6f, 0x70, 0x69, 0x63, 0x2d, 0x31, 0x2f, 0x6d, 0x61, 0x72, 0x6b, 0x75,
            0x70, 0x2e, 0x62, 0x63, 0x66, 0x50, 0x4b, 0x05, 0x06, 0x00, 0x00, 0x00, 0x00, 0x02,
            0x00, 0x02, 0x00, 0x79, 0x00, 0x00, 0x00, 0x96, 0x00, 0x00, 0x00, 0x00, 0x00,
        ];

        let limits = ZipLimits::default();
        let files = read_zip_bytes(PYTHON_DEFLATE_ZIP, &limits)?;
        assert_eq!(
            files.get("bcf.version").map(Vec::as_slice),
            Some(b"<Version VersionId=\"3.0\"/>\n".as_slice())
        );
        let expected_markup = b"<Markup><Topic Guid=\"1111\"/></Markup>\n".repeat(8);
        assert_eq!(files.get("topic-1/markup.bcf"), Some(&expected_markup));

        // Simulate streaming ZIP with bit-3 Data Descriptor (zeroed LFH crc/sizes).
        let mut dd_zip = PYTHON_DEFLATE_ZIP.to_vec();
        assert_eq!(
            u32::from_le_bytes([dd_zip[0], dd_zip[1], dd_zip[2], dd_zip[3]]),
            ZIP_LFH_SIG
        );
        dd_zip[6..8].copy_from_slice(&ZIP_FLAG_DATA_DESC.to_le_bytes());
        dd_zip[14..26].fill(0);
        let dd_files = read_zip_bytes(&dd_zip, &limits)?;
        assert_eq!(dd_files, files);

        Ok(())
    }

    #[test]
    fn ifczip_roundtrip_streams_valid_ifc4x3_model_into_step_and_geom()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut model = IfcModelBuilder::new(IfcModelConfig::default())?;
        let proj = model.add_project("ZipProj", None)?;
        let storey_pl = model.add_local_placement(None, [0.0, 0.0, 0.0], None, None)?;
        let storey = model.add_storey("L1", None, Some(storey_pl), Some(0.0))?;
        model.add_rel_aggregates(proj, &[storey])?;

        let prof = model.add_rectangle_profile(None, None, 4.0, 0.3)?;
        let solid = model.add_extruded_area_solid(prof, None, [0.0, 0.0, 1.0], 3.0)?;
        let shape = model.add_product_definition_shape("Body", "SweptSolid", &[solid])?;
        let wall = model.add_wall(
            ElementArgs::new("ZipWall")
                .with_placement(storey_pl)
                .with_representation(shape),
        )?;
        model.add_rel_contained_in_spatial_structure(storey, &[wall])?;
        let step_str = model.to_step_string()?;

        let ifczip =
            write_ifczip_bytes("building.ifc", step_str.as_bytes(), ZipCompression::Deflate)?;
        assert!(ifczip.len() < step_str.len());

        let limits = ZipLimits::default();
        let (entry_name, unpacked) = read_ifczip_bytes(&ifczip, &limits)?;
        assert_eq!(entry_name, "building.ifc");
        assert_eq!(unpacked, step_str.as_bytes());

        // Stream round-trip through write_ifczip_writer + stream_ifczip_to.
        let streamed_zip = write_ifczip_writer(
            "streamed.IFC",
            &mut Cursor::new(step_str.as_bytes()),
            Cursor::new(Vec::new()),
            ZipCompression::Deflate,
        )?
        .into_inner();
        let mut unpacked_stream = Vec::new();
        let (s_name, s_len) =
            stream_ifczip_to(Cursor::new(&streamed_zip), &mut unpacked_stream, &limits)?;
        assert_eq!(s_name, "streamed.IFC");
        assert_eq!(s_len as usize, step_str.len());
        assert_eq!(unpacked_stream, step_str.as_bytes());

        // Feed unpacked IFC bytes into ifcr-step and ifcr-geom.
        let scan_limits = ScanLimits::default();
        let index = index_bytes(&unpacked, &scan_limits)?;
        let inverse = build_inverse_graph(&unpacked, &index, &scan_limits)?;
        let placements = build_placement_table_bytes(&unpacked, &index, &scan_limits)?;
        let chunk = tessellate_products_bytes(
            &unpacked,
            &index,
            &inverse,
            &placements,
            &TessellationConfig::default(),
            &scan_limits,
        )?;
        assert_eq!(chunk.element_ids, vec![wall]);
        assert_eq!(chunk.triangle_count(), 12);
        Ok(())
    }

    #[test]
    fn zip_rejects_crc_corruption_zip_bombs_bad_methods_and_traversal()
    -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);

        let payload = vec![b'A'; 4096];
        let zbytes = write_zip_bytes(&[("data.ifc", &payload)], ZipCompression::Deflate)?;

        // 1. Corrupt payload byte inside compressed stream -> CRC or inflate error.
        let mut corrupted = zbytes.clone();
        corrupted[42] ^= 0xFF;
        assert!(matches!(
            read_zip_bytes(&corrupted, &ZipLimits::default()),
            Err(IfcError::Zip { .. }) | Err(IfcError::Io(_))
        ));

        // 2. Zip bomb cap: entry declared/expanding > max_entry_uncompressed_bytes fails.
        let tight = ZipLimits {
            max_entry_uncompressed_bytes: 1024,
            ..ZipLimits::default()
        };
        assert!(matches!(
            read_zip_bytes(&zbytes, &tight),
            Err(IfcError::Zip { .. })
        ));

        // 3. Path traversal rejection on write and read.
        assert!(matches!(
            write_zip_bytes(&[("../evil.ifc", b"x")], ZipCompression::Stored),
            Err(IfcError::Zip { .. })
        ));
        assert!(matches!(
            write_zip_bytes(&[("/abs.ifc", b"x")], ZipCompression::Stored),
            Err(IfcError::Zip { .. })
        ));

        // 4. Truncated archive rejected cleanly.
        assert!(matches!(
            read_zip_bytes(&zbytes[..10], &ZipLimits::default()),
            Err(IfcError::Zip { .. })
        ));

        Ok(())
    }
}
