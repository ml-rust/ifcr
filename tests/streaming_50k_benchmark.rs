//! 50,000-element IFC4.3 ADD2 streaming `.aecr-cache` benchmark and corruption test suite.

use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::time::Instant;

use ifcr::schema::IfcGuid;
use ifcr::{AecrCacheReader, AecrCacheWriter, CachedPropertyValue, IfcError};

const ELEMENT_COUNT: usize = 50_000;
const SAMPLE_COUNT: usize = 100;

const ELEMENT_TYPES: [&str; 6] = [
    "IFCWALL",
    "IFCCOLUMN",
    "IFCBEAM",
    "IFCSLAB",
    "IFCDOOR",
    "IFCWINDOW",
];

const PSET_NAMES: [&str; 6] = [
    "Pset_WallCommon",
    "Pset_ColumnCommon",
    "Pset_BeamCommon",
    "Pset_SlabCommon",
    "Pset_DoorCommon",
    "Pset_WindowCommon",
];

struct ExpectedElement {
    global_id: String,
    entity_type: &'static str,
    pset_name: &'static str,
    batch_id: i64,
    world_origin: [f64; 3],
    aabb_half_xy: [f32; 2],
    extrude_depth: f32,
}

fn make_guid(seed: u128) -> String {
    // Keep top two bits within 0..=3 per buildingSMART IFC GlobalId encoding.
    let bytes = seed.to_be_bytes();
    IfcGuid::from_bytes(bytes).to_string()
}

fn synthesize_50k_ifc4x3_step()
-> Result<(Vec<u8>, Vec<ExpectedElement>), Box<dyn std::error::Error>> {
    let mut step = String::with_capacity(24 * 1024 * 1024);
    step.push_str(
        "ISO-10303-21;\n\
         HEADER;\n\
         FILE_DESCRIPTION(('ViewDefinition [ReferenceView_V1.2]'),'2;1');\n\
         FILE_NAME('benchmark_50k.ifc','2026-12-06T00:00:00',('ifcr'),('ml-rust'),'ifcr','ifcr','');\n\
         FILE_SCHEMA(('IFC4X3_ADD2'));\n\
         ENDSEC;\n\
         DATA;\n",
    );

    // Base SI units, geometric context, and spatial hierarchy.
    let proj_guid = make_guid(1);
    let site_guid = make_guid(2);
    let bldg_guid = make_guid(3);
    let storey_guid = make_guid(4);
    let rel_agg1_guid = make_guid(5);
    let rel_agg2_guid = make_guid(6);
    let rel_agg3_guid = make_guid(7);

    // Storey world offset = (100.0, 200.0, 3.0) from Site(100,200,0) + Building(0,0,0) + Storey(0,0,3).
    writeln!(
        step,
        "#1=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);\n\
         #2=IFCSIUNIT(*,.PLANEANGLEUNIT.,$,.RADIAN.);\n\
         #3=IFCUNITASSIGNMENT((#1,#2));\n\
         #4=IFCCARTESIANPOINT((0.,0.,0.));\n\
         #5=IFCDIRECTION((0.,0.,1.));\n\
         #6=IFCDIRECTION((1.,0.,0.));\n\
         #7=IFCAXIS2PLACEMENT3D(#4,#5,#6);\n\
         #8=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-5,#7,$);\n\
         #9=IFCPROJECT('{proj_guid}',$,'Bench50k',$,$,$,$,(#8),#3);\n\
         #10=IFCCARTESIANPOINT((100.,200.,0.));\n\
         #11=IFCAXIS2PLACEMENT3D(#10,$,$);\n\
         #12=IFCLOCALPLACEMENT($,#11);\n\
         #13=IFCSITE('{site_guid}',$,'Site',$,$,#12,$,$,.ELEMENT.,$,$,$,$,$);\n\
         #14=IFCLOCALPLACEMENT(#12,#7);\n\
         #15=IFCBUILDING('{bldg_guid}',$,'Building',$,$,#14,$,$,.ELEMENT.,$,$,$);\n\
         #16=IFCCARTESIANPOINT((0.,0.,3.));\n\
         #17=IFCAXIS2PLACEMENT3D(#16,$,$);\n\
         #18=IFCLOCALPLACEMENT(#14,#17);\n\
         #19=IFCBUILDINGSTOREY('{storey_guid}',$,'Storey-1',$,$,#18,$,$,.ELEMENT.,3.);\n\
         #20=IFCRELAGGREGATES('{rel_agg1_guid}',$,$,$,#9,(#13));\n\
         #21=IFCRELAGGREGATES('{rel_agg2_guid}',$,$,$,#13,(#15));\n\
         #22=IFCRELAGGREGATES('{rel_agg3_guid}',$,$,$,#15,(#19));"
    )?;

    // Shared swept solid shapes per element type (6 shapes).
    // Dimensions: (x_dim, y_dim, depth)
    let dims: [(f64, f64, f64); 6] = [
        (4.0, 0.25, 3.0), // Wall
        (0.4, 0.4, 3.0),  // Column
        (0.3, 0.5, 4.0),  // Beam
        (5.0, 5.0, 0.25), // Slab
        (0.9, 0.1, 2.1),  // Door
        (1.4, 0.1, 1.2),  // Window
    ];

    let mut next_id = 30_u64;
    let mut shape_ids = [0_u64; 6];
    for (kind_idx, &(dx, dy, dz)) in dims.iter().enumerate() {
        let prof_id = next_id;
        let solid_id = next_id + 1;
        let rep_id = next_id + 2;
        let shape_id = next_id + 3;
        next_id += 4;
        shape_ids[kind_idx] = shape_id;
        writeln!(
            step,
            "#{prof_id}=IFCRECTANGLEPROFILEDEF(.AREA.,$,$,{dx:.2},{dy:.2});\n\
             #{solid_id}=IFCEXTRUDEDAREASOLID(#{prof_id},$,#5,{dz:.2});\n\
             #{rep_id}=IFCSHAPEREPRESENTATION(#8,'Body','SweptSolid',(#{solid_id}));\n\
             #{shape_id}=IFCPRODUCTDEFINITIONSHAPE($,$,(#{rep_id}));"
        )?;
    }

    let mut expected = Vec::with_capacity(ELEMENT_COUNT);
    let mut batch_buckets: Vec<(usize, i64, Vec<u64>)> = Vec::new();
    const BATCH_SIZE: usize = 200;

    for i in 0..ELEMENT_COUNT {
        let kind_idx = i % ELEMENT_TYPES.len();
        let entity_type = ELEMENT_TYPES[kind_idx];
        let pset_name = PSET_NAMES[kind_idx];
        let guid = make_guid(1000 + i as u128);

        let local_x = ((i % 250) as f64) * 2.5;
        let local_y = (((i / 250) % 200) as f64) * 2.5;
        let local_z = ((i / 50_000) as f64) * 3.0;

        let pt_id = next_id;
        let ax_id = next_id + 1;
        let pl_id = next_id + 2;
        let elem_id = next_id + 3;
        next_id += 4;

        writeln!(
            step,
            "#{pt_id}=IFCCARTESIANPOINT(({local_x:.1},{local_y:.1},{local_z:.1}));\n\
             #{ax_id}=IFCAXIS2PLACEMENT3D(#{pt_id},$,$);\n\
             #{pl_id}=IFCLOCALPLACEMENT(#18,#{ax_id});"
        )?;

        match entity_type {
            "IFCDOOR" | "IFCWINDOW" => {
                writeln!(
                    step,
                    "#{elem_id}={entity_type}('{guid}',$,'Elem-{i}',$,$,#{pl_id},#{shape},'T-{i}',2.1,0.9,.NOTDEFINED.,.NOTDEFINED.,$);",
                    shape = shape_ids[kind_idx]
                )?;
            }
            _ => {
                writeln!(
                    step,
                    "#{elem_id}={entity_type}('{guid}',$,'Elem-{i}',$,$,#{pl_id},#{shape},'T-{i}',.NOTDEFINED.);",
                    shape = shape_ids[kind_idx]
                )?;
            }
        }

        let batch_slot = (i / BATCH_SIZE) * ELEMENT_TYPES.len() + kind_idx;
        if batch_buckets.len() <= batch_slot {
            batch_buckets.resize_with(batch_slot + 1, || (0, 0, Vec::new()));
        }
        let batch_id = (i / BATCH_SIZE) as i64;
        batch_buckets[batch_slot].0 = kind_idx;
        batch_buckets[batch_slot].1 = batch_id;
        batch_buckets[batch_slot].2.push(elem_id);

        let (dx, dy, dz) = dims[kind_idx];
        expected.push(ExpectedElement {
            global_id: guid,
            entity_type,
            pset_name,
            batch_id,
            world_origin: [100.0 + local_x, 200.0 + local_y, 3.0 + local_z],
            aabb_half_xy: [(dx * 0.5) as f32, (dy * 0.5) as f32],
            extrude_depth: dz as f32,
        });
    }

    // Emit grouped property sets and IfcRelDefinesByProperties.
    let mut guid_seq = 1_000_000_u128;
    for (kind_idx, batch_id, elem_ids) in batch_buckets {
        if elem_ids.is_empty() {
            continue;
        }
        let pset_name = PSET_NAMES[kind_idx];
        let prop_ext_id = next_id;
        let prop_batch_id = next_id + 1;
        let prop_uval_id = next_id + 2;
        let pset_id = next_id + 3;
        let rel_id = next_id + 4;
        next_id += 5;

        let pset_guid = make_guid(guid_seq);
        let rel_guid = make_guid(guid_seq + 1);
        guid_seq += 2;

        let u_val = 0.20 + (kind_idx as f64) * 0.05;
        writeln!(
            step,
            "#{prop_ext_id}=IFCPROPERTYSINGLEVALUE('IsExternal',$,IFCBOOLEAN(.T.),$);\n\
             #{prop_batch_id}=IFCPROPERTYSINGLEVALUE('BatchId',$,IFCINTEGER({batch_id}),$);\n\
             #{prop_uval_id}=IFCPROPERTYSINGLEVALUE('ThermalTransmittance',$,IFCREAL({u_val:.2}),$);\n\
             #{pset_id}=IFCPROPERTYSET('{pset_guid}',$,'{pset_name}',$,(#{prop_ext_id},#{prop_batch_id},#{prop_uval_id}));"
        )?;

        write!(
            step,
            "#{rel_id}=IFCRELDEFINESBYPROPERTIES('{rel_guid}',$,$,$,("
        )?;
        for (pos, eid) in elem_ids.iter().enumerate() {
            if pos > 0 {
                step.push(',');
            }
            write!(step, "#{eid}")?;
        }
        writeln!(step, "),#{pset_id});")?;
    }

    step.push_str("ENDSEC;\nEND-ISO-10303-21;\n");
    Ok((step.into_bytes(), expected))
}

fn temp_path(suffix: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    let pid = std::process::id();
    p.push(format!("ifcr_bench_50k_{suffix}_{pid}.aecr-cache"));
    p
}

#[test]
fn streaming_50k_ifc4x3_cache_benchmark_and_integrity() -> Result<(), Box<dyn std::error::Error>> {
    let t_synth = Instant::now();
    let (step_bytes, expected) = synthesize_50k_ifc4x3_step()?;
    let synth_elapsed = t_synth.elapsed();
    assert_eq!(expected.len(), ELEMENT_COUNT);

    let cache_path = temp_path("main");
    let t_build = Instant::now();
    let report = AecrCacheWriter::write_from_step_bytes(&step_bytes, &cache_path)?;
    let build_elapsed = t_build.elapsed();

    assert_eq!(report.element_count, ELEMENT_COUNT);
    assert!(report.total_bytes > report.index_bytes);
    assert!(report.payload_bytes > 0);

    // Reopen from disk: fast preview open must read ONLY header + index table in < 1 s.
    let t_open = Instant::now();
    let mut reader = AecrCacheReader::open(&cache_path)?;
    let open_elapsed = t_open.elapsed();

    assert_eq!(reader.len(), ELEMENT_COUNT);

    // Verify all 50,000 elements have exact GlobalId, entity type, and preview AABB parity.
    for exp in &expected {
        let idx_entry = reader
            .get_index(&exp.global_id)
            .ok_or_else(|| format!("missing GlobalId {}", exp.global_id))?;
        assert_eq!(idx_entry.entity_type, exp.entity_type);
        let expected_min_x = exp.world_origin[0] as f32 - exp.aabb_half_xy[0];
        let expected_max_x = exp.world_origin[0] as f32 + exp.aabb_half_xy[0];
        let expected_max_z = exp.world_origin[2] as f32 + exp.extrude_depth;
        assert!((idx_entry.aabb_min[0] - expected_min_x).abs() < 1e-3);
        assert!((idx_entry.aabb_max[0] - expected_max_x).abs() < 1e-3);
        assert!((idx_entry.aabb_max[2] - expected_max_z).abs() < 1e-3);
    }

    // Lazy random hydration of 100 sampled elements spread across the full 50k range.
    let stride = ELEMENT_COUNT / SAMPLE_COUNT;
    let t_hydrate = Instant::now();
    for sample_idx in 0..SAMPLE_COUNT {
        let elem_idx = (sample_idx * stride + (sample_idx * 37) % stride) % ELEMENT_COUNT;
        let exp = &expected[elem_idx];
        let payload = reader.hydrate_element(&exp.global_id)?;

        assert_eq!(payload.global_id, exp.global_id);
        assert_eq!(payload.entity_type, exp.entity_type);
        assert!((payload.world_matrix[12] - exp.world_origin[0]).abs() < 1e-9);
        assert!((payload.world_matrix[13] - exp.world_origin[1]).abs() < 1e-9);
        assert!((payload.world_matrix[14] - exp.world_origin[2]).abs() < 1e-9);

        assert_eq!(payload.property_sets.len(), 1);
        let pset = &payload.property_sets[0];
        assert_eq!(pset.name, exp.pset_name);
        assert_eq!(pset.properties.len(), 3);
        assert_eq!(pset.properties[0].name, "IsExternal");
        assert_eq!(pset.properties[0].value, CachedPropertyValue::Bool(true));
        assert_eq!(pset.properties[1].name, "BatchId");
        assert_eq!(
            pset.properties[1].value,
            CachedPropertyValue::Integer(exp.batch_id)
        );
        assert!(!payload.raw_step_record.is_empty());
    }
    let hydrate_elapsed = t_hydrate.elapsed();

    eprintln!(
        "[50k IFC4.3 benchmark] step_mb={:.2} cache_mb={:.2} index_mb={:.2} synth={:?} build={:?} open={:?} hydrate_100={:?}",
        step_bytes.len() as f64 / (1024.0 * 1024.0),
        report.total_bytes as f64 / (1024.0 * 1024.0),
        report.index_bytes as f64 / (1024.0 * 1024.0),
        synth_elapsed,
        build_elapsed,
        open_elapsed,
        hydrate_elapsed,
    );

    // Corruption test 1: corrupted magic header.
    let bad_magic_path = temp_path("bad_magic");
    fs::copy(&cache_path, &bad_magic_path)?;
    {
        let mut f = OpenOptions::new().write(true).open(&bad_magic_path)?;
        f.seek(SeekFrom::Start(0))?;
        f.write_all(b"CORRUPT!")?;
    }
    assert!(matches!(
        AecrCacheReader::open(&bad_magic_path),
        Err(IfcError::Cache { .. })
    ));

    // Corruption test 2: truncated file (cuts off index section).
    let truncated_path = temp_path("truncated");
    fs::copy(&cache_path, &truncated_path)?;
    {
        let f = OpenOptions::new().write(true).open(&truncated_path)?;
        f.set_len(report.total_bytes / 2)?;
    }
    assert!(matches!(
        AecrCacheReader::open(&truncated_path),
        Err(IfcError::Cache { .. })
    ));

    // Corruption test 3: tampered payload byte detected on lazy hydration via CRC-32.
    let tampered_payload_path = temp_path("tampered_payload");
    fs::copy(&cache_path, &tampered_payload_path)?;
    let target_guid = expected[42].global_id.clone();
    let target_offset = reader
        .get_index(&target_guid)
        .ok_or("missing target index")?
        .payload_offset;
    {
        let mut f = OpenOptions::new()
            .write(true)
            .open(&tampered_payload_path)?;
        f.seek(SeekFrom::Start(target_offset + 6))?;
        f.write_all(&[0xFF, 0x00, 0xAA])?;
    }
    let mut tampered_reader = AecrCacheReader::open(&tampered_payload_path)?;
    assert!(matches!(
        tampered_reader.hydrate_element(&target_guid),
        Err(IfcError::Cache { .. })
    ));

    let _ = fs::remove_file(&cache_path);
    let _ = fs::remove_file(&bad_magic_path);
    let _ = fs::remove_file(&truncated_path);
    let _ = fs::remove_file(&tampered_payload_path);
    Ok(())
}
