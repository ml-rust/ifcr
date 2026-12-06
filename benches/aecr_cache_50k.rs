//! 50,000-element IFC4.3 `.aecr-cache` FluxBench suite for `ifcr`.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use fluxbench::flux;
use fluxbench::prelude::*;
use ifcr::schema::IfcGuid;
use ifcr::{AecrCacheReader, AecrCacheWriter};

type BenchResult<T> = Result<T, Box<dyn std::error::Error>>;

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

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn make_guid(seed: u128) -> String {
    let bytes = seed.to_be_bytes();
    IfcGuid::from_bytes(bytes).to_string()
}

fn temp_cache_path(suffix: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    let pid = std::process::id();
    p.push(format!("ifcr_fluxbench_50k_{suffix}_{pid}.aecr-cache"));
    p
}

fn synthesize_50k_ifc4x3_step() -> BenchResult<(Vec<u8>, Vec<String>)> {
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

    let proj_guid = make_guid(1);
    let site_guid = make_guid(2);
    let bldg_guid = make_guid(3);
    let storey_guid = make_guid(4);
    let rel_agg1_guid = make_guid(5);
    let rel_agg2_guid = make_guid(6);
    let rel_agg3_guid = make_guid(7);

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

    let dims: [(f64, f64, f64); 6] = [
        (4.0, 0.25, 3.0),
        (0.4, 0.4, 3.0),
        (0.3, 0.5, 4.0),
        (5.0, 5.0, 0.25),
        (0.9, 0.1, 2.1),
        (1.4, 0.1, 1.2),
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

    let mut guids = Vec::with_capacity(ELEMENT_COUNT);
    let mut batch_buckets: Vec<(usize, i64, Vec<u64>)> = Vec::new();
    const BATCH_SIZE: usize = 200;

    for i in 0..ELEMENT_COUNT {
        let kind_idx = i % ELEMENT_TYPES.len();
        let entity_type = ELEMENT_TYPES[kind_idx];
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

        guids.push(guid);
    }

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
    Ok((step.into_bytes(), guids))
}

#[flux::group(
    id = "aecr_cache_50k",
    description = "50,000-element IFC4.3 .aecr-cache build, preview open, and lazy hydration benchmarks"
)]
#[allow(dead_code)]
struct AecrCache50kGroup;

#[flux::bench(group = "aecr_cache_50k", throughput_elements = 50000)]
fn aecr_cache_build_50k(b: &mut Bencher) {
    let Ok((step_bytes, _)) = synthesize_50k_ifc4x3_step() else {
        return;
    };
    let cache_path = temp_cache_path("build");
    let _guard = TempFileGuard(cache_path.clone());

    b.iter(|| {
        AecrCacheWriter::write_from_step_bytes(&step_bytes, &cache_path)
            .map(|report| report.element_count)
    });
}

#[flux::bench(group = "aecr_cache_50k", throughput_elements = 50000)]
fn aecr_cache_open_50k(b: &mut Bencher) {
    let Ok((step_bytes, _)) = synthesize_50k_ifc4x3_step() else {
        return;
    };
    let cache_path = temp_cache_path("open");
    let _guard = TempFileGuard(cache_path.clone());
    if AecrCacheWriter::write_from_step_bytes(&step_bytes, &cache_path).is_err() {
        return;
    }

    b.iter(|| AecrCacheReader::open(&cache_path).map(|reader| reader.len()));
}

#[flux::bench(group = "aecr_cache_50k", throughput_elements = 100)]
fn aecr_cache_hydrate_100(b: &mut Bencher) {
    let Ok((step_bytes, guids)) = synthesize_50k_ifc4x3_step() else {
        return;
    };
    let cache_path = temp_cache_path("hydrate");
    let _guard = TempFileGuard(cache_path.clone());
    if AecrCacheWriter::write_from_step_bytes(&step_bytes, &cache_path).is_err() {
        return;
    }
    let Ok(mut reader) = AecrCacheReader::open(&cache_path) else {
        return;
    };

    let stride = ELEMENT_COUNT / SAMPLE_COUNT;
    let sample_guids: Vec<String> = (0..SAMPLE_COUNT)
        .map(|sample_idx| {
            let elem_idx = (sample_idx * stride + (sample_idx * 37) % stride) % ELEMENT_COUNT;
            guids[elem_idx].clone()
        })
        .collect();

    b.iter(|| {
        let mut hydrated_bytes = 0_usize;
        for guid in &sample_guids {
            if let Ok(payload) = reader.hydrate_element(guid) {
                hydrated_bytes += payload.raw_step_record.len();
            }
        }
        hydrated_bytes
    });
}

fn main() -> ExitCode {
    if let Err(err) = fluxbench::run() {
        eprintln!("fluxbench error: {err:#}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
