use std::fmt;
use std::str::FromStr;

use crate::error::SchemaError;

const ALPHABET: &[u8; 64] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$";
const INVALID_LUT: u8 = 0xFF;

const fn build_decode_lut() -> [u8; 256] {
    let mut lut = [INVALID_LUT; 256];
    let mut i = 0usize;
    while i < ALPHABET.len() {
        lut[ALPHABET[i] as usize] = i as u8;
        i += 1;
    }
    lut
}

static DECODE_LUT: [u8; 256] = build_decode_lut();

/// Compressed 128-bit `IfcGloballyUniqueId` supporting buildingSMART's 22-character base64 codec.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IfcGuid([u8; 16]);

impl IfcGuid {
    /// Wraps a raw 16-byte big-endian UUID payload.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }

    /// Returns the underlying 16-byte big-endian UUID payload.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }

    /// Parses a 22-character buildingSMART compressed IFC GlobalId string.
    ///
    /// Rejects lengths other than 22 bytes, characters outside
    /// `0-9A-Za-z_$`, and leading characters greater than `'3'`.
    pub fn parse(s: &str) -> Result<Self, SchemaError> {
        let raw = s.as_bytes();
        if raw.len() != 22 {
            return Err(SchemaError::InvalidGuid {
                detail: "IFC GlobalId must be exactly 22 characters",
            });
        }

        let mut digits = [0_u8; 22];
        for (dst, &byte) in digits.iter_mut().zip(raw.iter()) {
            let val = DECODE_LUT[byte as usize];
            if val == INVALID_LUT {
                return Err(SchemaError::InvalidGuid {
                    detail: "IFC GlobalId contains invalid character",
                });
            }
            *dst = val;
        }

        if digits[0] > 3 {
            return Err(SchemaError::InvalidGuid {
                detail: "IFC GlobalId leading character must be '0'..'3'",
            });
        }

        let mut out = [0_u8; 16];
        out[0] = (digits[0] << 6) | digits[1];
        for group in 0..5 {
            let bi = 1 + group * 3;
            let oi = 2 + group * 4;
            let v = (u32::from(digits[oi]) << 18)
                | (u32::from(digits[oi + 1]) << 12)
                | (u32::from(digits[oi + 2]) << 6)
                | u32::from(digits[oi + 3]);
            out[bi] = ((v >> 16) & 0xFF) as u8;
            out[bi + 1] = ((v >> 8) & 0xFF) as u8;
            out[bi + 2] = (v & 0xFF) as u8;
        }
        Ok(Self(out))
    }

    /// Encodes this 128-bit UUID into a 22-byte buildingSMART base64 ASCII array.
    #[must_use]
    pub const fn encode(&self) -> [u8; 22] {
        let b = &self.0;
        let mut out = [0_u8; 22];
        out[0] = ALPHABET[(b[0] >> 6) as usize];
        out[1] = ALPHABET[(b[0] & 0x3F) as usize];

        let mut group = 0usize;
        while group < 5 {
            let bi = 1 + group * 3;
            let oi = 2 + group * 4;
            let v = ((b[bi] as u32) << 16) | ((b[bi + 1] as u32) << 8) | (b[bi + 2] as u32);
            out[oi] = ALPHABET[((v >> 18) & 0x3F) as usize];
            out[oi + 1] = ALPHABET[((v >> 12) & 0x3F) as usize];
            out[oi + 2] = ALPHABET[((v >> 6) & 0x3F) as usize];
            out[oi + 3] = ALPHABET[(v & 0x3F) as usize];
            group += 1;
        }
        out
    }

    /// Encodes this UUID as an owned 22-character buildingSMART GlobalId `String`.
    #[must_use]
    pub fn to_string_22(&self) -> String {
        self.encode().iter().map(|&b| char::from(b)).collect()
    }
}

impl fmt::Display for IfcGuid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let encoded = self.encode();
        let s = std::str::from_utf8(&encoded).map_err(|_| fmt::Error)?;
        f.write_str(s)
    }
}

impl FromStr for IfcGuid {
    type Err = SchemaError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl TryFrom<&str> for IfcGuid {
    type Error = SchemaError;

    fn try_from(s: &str) -> Result<Self, Self::Error> {
        Self::parse(s)
    }
}

impl From<[u8; 16]> for IfcGuid {
    fn from(bytes: [u8; 16]) -> Self {
        Self::from_bytes(bytes)
    }
}

impl From<IfcGuid> for [u8; 16] {
    fn from(guid: IfcGuid) -> Self {
        guid.0
    }
}

#[cfg(test)]
mod tests {
    use super::IfcGuid;
    use crate::error::SchemaError;

    #[test]
    fn round_trips_valid_guids_and_extremes() -> Result<(), Box<dyn std::error::Error>> {
        let zero = IfcGuid::from_bytes([0_u8; 16]);
        assert_eq!(zero.to_string_22(), "0000000000000000000000");
        assert_eq!(IfcGuid::parse("0000000000000000000000")?, zero);

        let max = IfcGuid::from([0xFF_u8; 16]);
        assert_eq!(max.to_string_22(), "3$$$$$$$$$$$$$$$$$$$$$");
        assert_eq!(max.to_string(), "3$$$$$$$$$$$$$$$$$$$$$");
        assert_eq!("3$$$$$$$$$$$$$$$$$$$$$".parse::<IfcGuid>()?, max);
        assert_eq!(IfcGuid::try_from("3$$$$$$$$$$$$$$$$$$$$$")?, max);

        let sample_bytes = [
            0x20, 0x84, 0x15, 0x20, 0x34, 0xE2, 0x4F, 0x95, 0xB4, 0xC1, 0x1A, 0x2B, 0x3C, 0x4D,
            0x5E, 0x6F,
        ];
        let guid = IfcGuid::from_bytes(sample_bytes);
        let encoded = guid.to_string_22();
        assert_eq!(encoded.len(), 22);
        assert!(encoded.starts_with("0WX1KW"));
        let decoded = IfcGuid::parse(&encoded)?;
        assert_eq!(decoded.as_bytes(), &sample_bytes);

        let canonical = "2O2Fr$t4X7Zf8NOew3FLOH";
        assert_eq!(IfcGuid::parse(canonical)?.to_string_22(), canonical);
        Ok(())
    }

    #[test]
    fn rejects_invalid_length_characters_and_leading_digit() {
        for bad in [
            "",
            "000000000000000000000",   // len 21
            "00000000000000000000000", // len 23
            "000000000000000000000!",  // invalid char '!'
            "000000000000000000000-",  // invalid char '-'
            "00000000000000000000é",   // multi-byte UTF-8
            "4000000000000000000000",  // leading char > '3'
            "A000000000000000000000",  // leading char > '3'
            "$000000000000000000000",  // leading char > '3'
        ] {
            assert!(
                matches!(IfcGuid::parse(bad), Err(SchemaError::InvalidGuid { .. })),
                "expected InvalidGuid for {bad:?}"
            );
        }
    }
}
