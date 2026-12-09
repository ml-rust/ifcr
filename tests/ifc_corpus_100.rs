//! Deterministic 100-model multi-schema IFC corpus harness covering 10 archetypes across
//! `IFC2X3`, `IFC4`, and `IFC4X3_ADD2`, millimeter/meter units, and arbitrary yaw rotations.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufReader, Write as _};
use std::path::PathBuf;

use ifcr::geom::{
    DiagnosticReason, TessellationConfig, TriMesh, tessellate_products_instanced_bytes,
    tessellate_products_instanced_reader,
};
use ifcr::schema::{
    IfcGuid, IfcSchemaVersion, build_placement_table_bytes, build_placement_table_reader,
    extract_alignments, extract_element_metadata, extract_georeferencing_bytes,
};
use ifcr::step::{
    ScanLimits, build_inverse_graph, build_inverse_graph_reader, index_bytes, index_reader,
};

const VARIANTS_PER_ARCHETYPE: usize = 10;

type GeneratedStep = (Vec<u8>, Vec<(u64, String)>);

/// Ten parametric IFC archetypes (10 variants each = 100 models total).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Archetype {
    ArchWallsOpenings = 0,
    ArchSlabsRoofsStairs = 1,
    StructuralSteelFrames = 2,
    StructuralRebar = 3,
    MepHvacPiping = 4,
    CivilInfrastructure = 5,
    InstancedMegaAssembly = 6,
    AxisFallbackWalls = 7,
    InvertedWindingShells = 8,
    ProxiesAndEmptyShapes = 9,
}

impl Archetype {
    const ALL: [Self; 10] = [
        Self::ArchWallsOpenings,
        Self::ArchSlabsRoofsStairs,
        Self::StructuralSteelFrames,
        Self::StructuralRebar,
        Self::MepHvacPiping,
        Self::CivilInfrastructure,
        Self::InstancedMegaAssembly,
        Self::AxisFallbackWalls,
        Self::InvertedWindingShells,
        Self::ProxiesAndEmptyShapes,
    ];
}

#[derive(Debug, Clone, Copy)]
struct ModelParams {
    archetype: Archetype,
    variant: usize,
    schema: IfcSchemaVersion,
    unit_mm: bool,
    yaw_rad: f64,
    seed: u64,
}

impl ModelParams {
    fn for_case(archetype: Archetype, variant: usize) -> Self {
        let schema = match archetype {
            Archetype::CivilInfrastructure => IfcSchemaVersion::Ifc4x3Add2,
            _ => match variant % 3 {
                0 => IfcSchemaVersion::Ifc2x3,
                1 => IfcSchemaVersion::Ifc4Add2Tc1,
                _ => IfcSchemaVersion::Ifc4x3Add2,
            },
        };
        let unit_mm = variant % 2 == 1;
        let yaw_rad = (variant as f64) * 0.37;
        let seed = ((archetype as u64 + 1) << 32)
            ^ (variant as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        Self {
            archetype,
            variant,
            schema,
            unit_mm,
            yaw_rad,
            seed,
        }
    }
}

/// Deterministic SplitMix64 PRNG for parametric model dimensions.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
}

/// Guard that removes a temporary file on drop.
struct TempFileGuard {
    path: PathBuf,
}

impl TempFileGuard {
    fn new(name: &str) -> Self {
        Self {
            path: std::env::temp_dir().join(name),
        }
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

struct GeneratedModel {
    bytes: Vec<u8>,
    expected_guids: Vec<(u64, String)>,
    expected_protos: usize,
    expected_instances: usize,
    expected_georef: Option<[f64; 3]>,
}

/// Stateful STEP Part 21 builder for deterministic parametric IFC models.
struct StepGen {
    buf: String,
    next_id: u64,
    seed: u64,
    scale: f64,
    product_ids: Vec<u64>,
    expected_guids: Vec<(u64, String)>,
}

impl StepGen {
    const DIR_Z_ID: u64 = 5;
    const CONTEXT_ID: u64 = 8;
    const STOREY_PL_ID: u64 = 16;
    const STOREY_ID: u64 = 17;

    fn new(params: &ModelParams) -> Result<Self, std::fmt::Error> {
        let scale = if params.unit_mm { 1000.0 } else { 1.0 };
        let unit_prefix = if params.unit_mm { ".MILLI." } else { "$" };
        let cos_y = params.yaw_rad.cos();
        let sin_y = params.yaw_rad.sin();

        let mut sgen = Self {
            buf: String::with_capacity(16 * 1024),
            next_id: 100,
            seed: params.seed,
            scale,
            product_ids: Vec::new(),
            expected_guids: Vec::new(),
        };

        let schema_str = params.schema.as_str();
        writeln!(
            sgen.buf,
            "ISO-10303-21;\n\
             HEADER;\n\
             FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');\n\
             FILE_NAME('corpus_{}_{}.ifc','2026-12-09T00:00:00',('ifcr'),('ml-rust'),'ifcr','ifcr','');\n\
             FILE_SCHEMA(('{schema_str}'));\n\
             ENDSEC;\n\
             DATA;",
            params.archetype as usize, params.variant
        )?;

        let g_proj = sgen.make_guid(9);
        let g_site = sgen.make_guid(11);
        let g_bldg = sgen.make_guid(15);
        let g_storey = sgen.make_guid(17);
        let g_agg1 = sgen.make_guid(18);
        let g_agg2 = sgen.make_guid(19);
        let g_agg3 = sgen.make_guid(20);

        writeln!(
            sgen.buf,
            "#1=IFCSIUNIT(*,.LENGTHUNIT.,{unit_prefix},.METRE.);\n\
             #2=IFCSIUNIT(*,.PLANEANGLEUNIT.,$,.RADIAN.);\n\
             #3=IFCUNITASSIGNMENT((#1,#2));\n\
             #4=IFCCARTESIANPOINT((0.,0.,0.));\n\
             #5=IFCDIRECTION((0.,0.,1.));\n\
             #6=IFCDIRECTION((1.,0.,0.));\n\
             #7=IFCAXIS2PLACEMENT3D(#4,#5,#6);\n\
             #8=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-5,#7,$);\n\
             #9=IFCPROJECT('{g_proj}',$,'CorpusModel',$,$,$,$,(#8),#3);\n\
             #10=IFCLOCALPLACEMENT($,#7);\n\
             #11=IFCSITE('{g_site}',$,'Site',$,$,#10,$,$,.ELEMENT.,$,$,$,$,$);\n\
             #12=IFCDIRECTION(({cos_y:.12},{sin_y:.12},0.));\n\
             #13=IFCAXIS2PLACEMENT3D(#4,#5,#12);\n\
             #14=IFCLOCALPLACEMENT(#10,#13);\n\
             #15=IFCBUILDING('{g_bldg}',$,'Building',$,$,#14,$,$,.ELEMENT.,$,$,$);\n\
             #16=IFCLOCALPLACEMENT(#14,#7);\n\
             #17=IFCBUILDINGSTOREY('{g_storey}',$,'Storey-0',$,$,#16,$,$,.ELEMENT.,0.);\n\
             #18=IFCRELAGGREGATES('{g_agg1}',$,$,$,#9,(#11));\n\
             #19=IFCRELAGGREGATES('{g_agg2}',$,$,$,#11,(#15));\n\
             #20=IFCRELAGGREGATES('{g_agg3}',$,$,$,#15,(#17));"
        )?;

        Ok(sgen)
    }

    fn alloc(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn s(&self, meters: f64) -> f64 {
        meters * self.scale
    }

    fn make_guid(&self, entity_id: u64) -> String {
        let raw = (u128::from(self.seed) << 64) | u128::from(entity_id);
        IfcGuid::from_bytes(raw.to_be_bytes()).to_string()
    }

    fn pt3(&mut self, x_m: f64, y_m: f64, z_m: f64) -> Result<u64, std::fmt::Error> {
        let id = self.alloc();
        writeln!(
            self.buf,
            "#{id}=IFCCARTESIANPOINT(({:.6},{:.6},{:.6}));",
            self.s(x_m),
            self.s(y_m),
            self.s(z_m)
        )?;
        Ok(id)
    }

    fn pt2(&mut self, x_m: f64, y_m: f64) -> Result<u64, std::fmt::Error> {
        let id = self.alloc();
        writeln!(
            self.buf,
            "#{id}=IFCCARTESIANPOINT(({:.6},{:.6}));",
            self.s(x_m),
            self.s(y_m)
        )?;
        Ok(id)
    }

    fn dir3(&mut self, x: f64, y: f64, z: f64) -> Result<u64, std::fmt::Error> {
        let id = self.alloc();
        writeln!(self.buf, "#{id}=IFCDIRECTION(({x:.12},{y:.12},{z:.12}));")?;
        Ok(id)
    }

    fn placement(
        &mut self,
        parent_pl: u64,
        x_m: f64,
        y_m: f64,
        z_m: f64,
    ) -> Result<u64, std::fmt::Error> {
        let pt = self.pt3(x_m, y_m, z_m)?;
        let ax = self.alloc();
        writeln!(self.buf, "#{ax}=IFCAXIS2PLACEMENT3D(#{pt},$,$);")?;
        let pl = self.alloc();
        writeln!(self.buf, "#{pl}=IFCLOCALPLACEMENT(#{parent_pl},#{ax});")?;
        Ok(pl)
    }

    fn placement_rotated(
        &mut self,
        parent_pl: u64,
        x_m: f64,
        y_m: f64,
        z_m: f64,
        z_dir: [f64; 3],
        x_dir: [f64; 3],
    ) -> Result<u64, std::fmt::Error> {
        let pt = self.pt3(x_m, y_m, z_m)?;
        let dz = self.dir3(z_dir[0], z_dir[1], z_dir[2])?;
        let dx = self.dir3(x_dir[0], x_dir[1], x_dir[2])?;
        let ax = self.alloc();
        writeln!(self.buf, "#{ax}=IFCAXIS2PLACEMENT3D(#{pt},#{dz},#{dx});")?;
        let pl = self.alloc();
        writeln!(self.buf, "#{pl}=IFCLOCALPLACEMENT(#{parent_pl},#{ax});")?;
        Ok(pl)
    }

    fn extrude_profile(&mut self, profile_id: u64, depth_m: f64) -> Result<u64, std::fmt::Error> {
        let solid = self.alloc();
        writeln!(
            self.buf,
            "#{solid}=IFCEXTRUDEDAREASOLID(#{profile_id},$,#{},{:.6});",
            Self::DIR_Z_ID,
            self.s(depth_m)
        )?;
        Ok(solid)
    }

    fn extrude_rect_pds(
        &mut self,
        dx_m: f64,
        dy_m: f64,
        dz_m: f64,
    ) -> Result<u64, std::fmt::Error> {
        let prof = self.alloc();
        writeln!(
            self.buf,
            "#{prof}=IFCRECTANGLEPROFILEDEF(.AREA.,$,$,{:.6},{:.6});",
            self.s(dx_m),
            self.s(dy_m)
        )?;
        let solid = self.extrude_profile(prof, dz_m)?;
        self.body_pds("SweptSolid", &[solid])
    }

    fn body_pds(&mut self, rep_type: &str, items: &[u64]) -> Result<u64, std::fmt::Error> {
        self.shape_pds("Body", rep_type, items)
    }

    fn shape_pds(
        &mut self,
        ident: &str,
        rep_type: &str,
        items: &[u64],
    ) -> Result<u64, std::fmt::Error> {
        let rep = self.alloc();
        write!(
            self.buf,
            "#{rep}=IFCSHAPEREPRESENTATION(#{},'{ident}','{rep_type}',(",
            Self::CONTEXT_ID
        )?;
        for (i, &item_id) in items.iter().enumerate() {
            if i > 0 {
                self.buf.push(',');
            }
            write!(self.buf, "#{item_id}")?;
        }
        writeln!(self.buf, "));")?;
        let pds = self.alloc();
        writeln!(self.buf, "#{pds}=IFCPRODUCTDEFINITIONSHAPE($,$,(#{rep}));")?;
        Ok(pds)
    }

    fn record_product(&mut self, id: u64, guid: String, contain_in_storey: bool) {
        self.expected_guids.push((id, guid));
        if contain_in_storey {
            self.product_ids.push(id);
        }
    }

    fn add_element(
        &mut self,
        entity_type: &str,
        name: &str,
        pl_id: u64,
        pds_id: u64,
        tag: &str,
        contain_in_storey: bool,
    ) -> Result<u64, std::fmt::Error> {
        let id = self.alloc();
        let guid = self.make_guid(id);
        writeln!(
            self.buf,
            "#{id}={entity_type}('{guid}',$,'{name}',$,$,#{pl_id},#{pds_id},'{tag}');"
        )?;
        self.record_product(id, guid, contain_in_storey);
        Ok(id)
    }

    fn finish(mut self) -> Result<GeneratedStep, std::fmt::Error> {
        if !self.product_ids.is_empty() {
            let rel_id = self.alloc();
            let guid = self.make_guid(rel_id);
            write!(
                self.buf,
                "#{rel_id}=IFCRELCONTAINEDINSPATIALSTRUCTURE('{guid}',$,$,$,("
            )?;
            for (i, &pid) in self.product_ids.iter().enumerate() {
                if i > 0 {
                    self.buf.push(',');
                }
                write!(self.buf, "#{pid}")?;
            }
            writeln!(self.buf, "),#{});", Self::STOREY_ID)?;
        }
        self.buf.push_str("ENDSEC;\nEND-ISO-10303-21;\n");
        Ok((self.buf.into_bytes(), self.expected_guids))
    }
}

fn generate_model(params: &ModelParams) -> Result<GeneratedModel, std::fmt::Error> {
    let mut rng = SplitMix64::new(params.seed);
    let mut sgen = StepGen::new(params)?;
    let mut expected_protos = 0_usize;
    let mut expected_instances = 0_usize;
    let mut expected_georef = None;

    match params.archetype {
        Archetype::ArchWallsOpenings => gen_arch_walls_openings(&mut sgen, &mut rng)?,
        Archetype::ArchSlabsRoofsStairs => gen_arch_slabs_roofs_stairs(&mut sgen, &mut rng)?,
        Archetype::StructuralSteelFrames => gen_structural_steel_frames(&mut sgen, &mut rng)?,
        Archetype::StructuralRebar => gen_structural_rebar(&mut sgen, &mut rng)?,
        Archetype::MepHvacPiping => gen_mep_hvac_piping(&mut sgen, &mut rng)?,
        Archetype::CivilInfrastructure => {
            expected_georef = Some(gen_civil_infrastructure(&mut sgen, &mut rng)?);
        }
        Archetype::InstancedMegaAssembly => {
            let (protos, instances) =
                gen_instanced_mega_assembly(&mut sgen, &mut rng, params.variant)?;
            expected_protos = protos;
            expected_instances = instances;
        }
        Archetype::AxisFallbackWalls => gen_axis_fallback_walls(&mut sgen, &mut rng)?,
        Archetype::InvertedWindingShells => gen_inverted_winding_shells(&mut sgen, &mut rng)?,
        Archetype::ProxiesAndEmptyShapes => gen_proxies_and_empty_shapes(&mut sgen, &mut rng)?,
    }

    let (bytes, expected_guids) = sgen.finish()?;
    Ok(GeneratedModel {
        bytes,
        expected_guids,
        expected_protos,
        expected_instances,
        expected_georef,
    })
}

/// Archetype 1: Arch walls & openings (`IFCWALL`, `IFCWALLSTANDARDCASE`, `IFCOPENINGELEMENT`,
/// `IFCDOOR`, `IFCWINDOW`, `IfcRelVoidsElement`, `IfcRelFillsElement`).
fn gen_arch_walls_openings(
    sgen: &mut StepGen,
    rng: &mut SplitMix64,
) -> Result<(), std::fmt::Error> {
    let wall_len = rng.range(5.0, 8.0);
    let wall_thk = rng.range(0.22, 0.32);
    let wall_h = rng.range(2.8, 3.6);

    // Wall 1 (IFCWALL) with door opening and IFCDOOR fill.
    let w1_pl = sgen.placement(StepGen::STOREY_PL_ID, 0.0, 0.0, 0.0)?;
    let w1_pds = sgen.extrude_rect_pds(wall_len, wall_thk, wall_h)?;
    let w1_id = sgen.add_element("IFCWALL", "ExtWall-1", w1_pl, w1_pds, "W-01", true)?;

    let op1_pl = sgen.placement(w1_pl, 0.0, 0.0, 0.0)?;
    let op1_pds = sgen.extrude_rect_pds(1.0, wall_thk + 0.2, 2.1)?;
    let op1_id = sgen.add_element(
        "IFCOPENINGELEMENT",
        "DoorOp-1",
        op1_pl,
        op1_pds,
        "O-01",
        false,
    )?;

    let rv1 = sgen.alloc();
    let rv1_g = sgen.make_guid(rv1);
    writeln!(
        sgen.buf,
        "#{rv1}=IFCRELVOIDSELEMENT('{rv1_g}',$,$,$,#{w1_id},#{op1_id});"
    )?;

    let door_pl = sgen.placement(op1_pl, 0.0, 0.0, 0.0)?;
    let door_pds = sgen.extrude_rect_pds(0.92, 0.08, 2.05)?;
    let door_id = sgen.alloc();
    let door_g = sgen.make_guid(door_id);
    writeln!(
        sgen.buf,
        "#{door_id}=IFCDOOR('{door_g}',$,'EntryDoor',$,$,#{door_pl},#{door_pds},'D-01',{:.6},{:.6});",
        sgen.s(2.05),
        sgen.s(0.92)
    )?;
    sgen.record_product(door_id, door_g, true);

    let rf1 = sgen.alloc();
    let rf1_g = sgen.make_guid(rf1);
    writeln!(
        sgen.buf,
        "#{rf1}=IFCRELFILLSELEMENT('{rf1_g}',$,$,$,#{op1_id},#{door_id});"
    )?;

    // Wall 2 (IFCWALLSTANDARDCASE) with window opening and IFCWINDOW fill.
    let w2_pl = sgen.placement(StepGen::STOREY_PL_ID, 0.0, 4.5, 0.0)?;
    let w2_pds = sgen.extrude_rect_pds(wall_len, wall_thk, wall_h)?;
    let w2_id = sgen.add_element(
        "IFCWALLSTANDARDCASE",
        "StdWall-2",
        w2_pl,
        w2_pds,
        "W-02",
        true,
    )?;

    let op2_pl = sgen.placement(w2_pl, 0.2, 0.0, 1.0)?;
    let op2_pds = sgen.extrude_rect_pds(1.4, wall_thk + 0.2, 1.2)?;
    let op2_id = sgen.add_element(
        "IFCOPENINGELEMENT",
        "WinOp-1",
        op2_pl,
        op2_pds,
        "O-02",
        false,
    )?;

    let rv2 = sgen.alloc();
    let rv2_g = sgen.make_guid(rv2);
    writeln!(
        sgen.buf,
        "#{rv2}=IFCRELVOIDSELEMENT('{rv2_g}',$,$,$,#{w2_id},#{op2_id});"
    )?;

    let win_pl = sgen.placement(op2_pl, 0.0, 0.0, 0.0)?;
    let win_pds = sgen.extrude_rect_pds(1.36, 0.08, 1.16)?;
    let win_id = sgen.alloc();
    let win_g = sgen.make_guid(win_id);
    writeln!(
        sgen.buf,
        "#{win_id}=IFCWINDOW('{win_g}',$,'Win-1',$,$,#{win_pl},#{win_pds},'WN-01',{:.6},{:.6});",
        sgen.s(1.16),
        sgen.s(1.36)
    )?;
    sgen.record_product(win_id, win_g, true);

    let rf2 = sgen.alloc();
    let rf2_g = sgen.make_guid(rf2);
    writeln!(
        sgen.buf,
        "#{rf2}=IFCRELFILLSELEMENT('{rf2_g}',$,$,$,#{op2_id},#{win_id});"
    )?;

    Ok(())
}

/// Archetype 2: Arch slabs, roofs, and stairs (`IFCSLAB`, `IFCROOF`, `IFCSTAIR`).
fn gen_arch_slabs_roofs_stairs(
    sgen: &mut StepGen,
    rng: &mut SplitMix64,
) -> Result<(), std::fmt::Error> {
    let span_x = rng.range(6.0, 10.0);
    let span_y = rng.range(5.0, 8.0);
    let slab_t = rng.range(0.2, 0.35);

    // Slab 1: arbitrary closed polygon with inner stair-well void.
    let o0 = sgen.pt2(0.0, 0.0)?;
    let o1 = sgen.pt2(span_x, 0.0)?;
    let o2 = sgen.pt2(span_x, span_y)?;
    let o3 = sgen.pt2(0.0, span_y)?;
    let outer_poly = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{outer_poly}=IFCPOLYLINE((#{o0},#{o1},#{o2},#{o3},#{o0}));"
    )?;

    let i0 = sgen.pt2(1.0, 1.0)?;
    let i1 = sgen.pt2(3.0, 1.0)?;
    let i2 = sgen.pt2(3.0, 2.5)?;
    let i3 = sgen.pt2(1.0, 2.5)?;
    let inner_poly = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{inner_poly}=IFCPOLYLINE((#{i0},#{i1},#{i2},#{i3},#{i0}));"
    )?;

    let slab_prof = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{slab_prof}=IFCARBITRARYPROFILEDEFWITHVOIDS(.AREA.,'FloorSlab',#{outer_poly},(#{inner_poly}));"
    )?;
    let slab_solid = sgen.extrude_profile(slab_prof, slab_t)?;
    let slab_pds = sgen.body_pds("SweptSolid", &[slab_solid])?;
    let slab_pl = sgen.placement(StepGen::STOREY_PL_ID, 0.0, 0.0, 0.0)?;
    sgen.add_element("IFCSLAB", "FloorSlab-1", slab_pl, slab_pds, "SL-01", true)?;

    // Slab 2: simple balcony slab.
    let balc_pl = sgen.placement(StepGen::STOREY_PL_ID, span_x + 1.0, 2.0, 0.0)?;
    let balc_pds = sgen.extrude_rect_pds(2.0, 3.0, 0.2)?;
    sgen.add_element("IFCSLAB", "Balcony-1", balc_pl, balc_pds, "SL-02", true)?;

    // Sloped roof (tilted around Y axis by ~15 degrees).
    let tilt = rng.range(0.15, 0.35);
    let roof_pl = sgen.placement_rotated(
        StepGen::STOREY_PL_ID,
        span_x * 0.5,
        span_y * 0.5,
        3.5,
        [-tilt.sin(), 0.0, tilt.cos()],
        [tilt.cos(), 0.0, tilt.sin()],
    )?;
    let roof_pds = sgen.extrude_rect_pds(span_x + 0.6, span_y + 0.6, 0.22)?;
    sgen.add_element("IFCROOF", "PitchedRoof-1", roof_pl, roof_pds, "RF-01", true)?;

    // Stepped stair with 6 extruded treads in one representation.
    let mut step_solids = Vec::with_capacity(6);
    for s_idx in 0..6_usize {
        let prof = sgen.alloc();
        writeln!(
            sgen.buf,
            "#{prof}=IFCRECTANGLEPROFILEDEF(.AREA.,$,$,{:.6},{:.6});",
            sgen.s(0.3),
            sgen.s(1.2)
        )?;
        let pt = sgen.pt3((s_idx as f64) * 0.3, 0.0, (s_idx as f64) * 0.18)?;
        let ax = sgen.alloc();
        writeln!(sgen.buf, "#{ax}=IFCAXIS2PLACEMENT3D(#{pt},$,$);")?;
        let solid = sgen.alloc();
        writeln!(
            sgen.buf,
            "#{solid}=IFCEXTRUDEDAREASOLID(#{prof},#{ax},#{},{:.6});",
            StepGen::DIR_Z_ID,
            sgen.s(0.18)
        )?;
        step_solids.push(solid);
    }
    let stair_pds = sgen.body_pds("SweptSolid", &step_solids)?;
    let stair_pl = sgen.placement(StepGen::STOREY_PL_ID, 1.2, 1.5, 0.0)?;
    sgen.add_element(
        "IFCSTAIR",
        "MainStair-1",
        stair_pl,
        stair_pds,
        "ST-01",
        true,
    )?;

    Ok(())
}

/// Archetype 3: Structural steel/RC frames & plates (`IFCCOLUMN`, `IFCBEAM`, `IFCPLATE` with
/// I/L/T/U/RHS profiles).
fn gen_structural_steel_frames(
    sgen: &mut StepGen,
    rng: &mut SplitMix64,
) -> Result<(), std::fmt::Error> {
    let col_h = rng.range(3.2, 4.5);
    let beam_l = rng.range(4.5, 7.0);

    // 1. I-shape steel column.
    let i_prof = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{i_prof}=IFCISHAPEPROFILEDEF(.AREA.,'IPE300',$,{:.6},{:.6},{:.6},{:.6},{:.6});",
        sgen.s(0.15),
        sgen.s(0.30),
        sgen.s(0.008),
        sgen.s(0.012),
        sgen.s(0.015)
    )?;
    let i_solid = sgen.extrude_profile(i_prof, col_h)?;
    let i_pds = sgen.body_pds("SweptSolid", &[i_solid])?;
    let i_pl = sgen.placement(StepGen::STOREY_PL_ID, 0.0, 0.0, 0.0)?;
    sgen.add_element("IFCCOLUMN", "Col-I", i_pl, i_pds, "C-01", true)?;

    // 2. RHS (rectangular hollow section) column.
    let rhs_prof = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{rhs_prof}=IFCRECTANGLEHOLLOWPROFILEDEF(.AREA.,'RHS200',$,{:.6},{:.6},{:.6},$,$);",
        sgen.s(0.20),
        sgen.s(0.20),
        sgen.s(0.012)
    )?;
    let rhs_solid = sgen.extrude_profile(rhs_prof, col_h)?;
    let rhs_pds = sgen.body_pds("SweptSolid", &[rhs_solid])?;
    let rhs_pl = sgen.placement(StepGen::STOREY_PL_ID, beam_l, 0.0, 0.0)?;
    sgen.add_element("IFCCOLUMN", "Col-RHS", rhs_pl, rhs_pds, "C-02", true)?;

    // 3. L-shape beam (extruded horizontally along +X via rotated placement).
    let l_prof = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{l_prof}=IFCLSHAPEPROFILEDEF(.AREA.,'L120',$,{:.6},{:.6},{:.6},{:.6},$,$);",
        sgen.s(0.12),
        sgen.s(0.10),
        sgen.s(0.012),
        sgen.s(0.010)
    )?;
    let l_solid = sgen.extrude_profile(l_prof, beam_l)?;
    let l_pds = sgen.body_pds("SweptSolid", &[l_solid])?;
    let l_pl = sgen.placement_rotated(
        StepGen::STOREY_PL_ID,
        0.0,
        0.0,
        col_h,
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    )?;
    sgen.add_element("IFCBEAM", "Beam-L", l_pl, l_pds, "B-01", true)?;

    // 4. T-shape beam.
    let t_prof = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{t_prof}=IFCTSHAPEPROFILEDEF(.AREA.,'T160',$,{:.6},{:.6},{:.6},{:.6},{:.6},$,$,$,$);",
        sgen.s(0.16),
        sgen.s(0.16),
        sgen.s(0.010),
        sgen.s(0.014),
        sgen.s(0.012)
    )?;
    let t_solid = sgen.extrude_profile(t_prof, beam_l)?;
    let t_pds = sgen.body_pds("SweptSolid", &[t_solid])?;
    let t_pl = sgen.placement_rotated(
        StepGen::STOREY_PL_ID,
        0.0,
        2.5,
        col_h,
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    )?;
    sgen.add_element("IFCBEAM", "Beam-T", t_pl, t_pds, "B-02", true)?;

    // 5. U-shape channel beam.
    let u_prof = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{u_prof}=IFCUSHAPEPROFILEDEF(.AREA.,'UPN180',$,{:.6},{:.6},{:.6},{:.6},{:.6},$,$,$);",
        sgen.s(0.18),
        sgen.s(0.07),
        sgen.s(0.008),
        sgen.s(0.011),
        sgen.s(0.010)
    )?;
    let u_solid = sgen.extrude_profile(u_prof, beam_l)?;
    let u_pds = sgen.body_pds("SweptSolid", &[u_solid])?;
    let u_pl = sgen.placement_rotated(
        StepGen::STOREY_PL_ID,
        0.0,
        5.0,
        col_h,
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    )?;
    sgen.add_element("IFCBEAM", "Beam-U", u_pl, u_pds, "B-03", true)?;

    // 6. Baseplate (IFCPLATE).
    let plate_pl = sgen.placement(StepGen::STOREY_PL_ID, 0.0, 0.0, -0.02)?;
    let plate_pds = sgen.extrude_rect_pds(0.45, 0.45, 0.02)?;
    sgen.add_element(
        "IFCPLATE",
        "BasePlate-1",
        plate_pl,
        plate_pds,
        "PL-01",
        true,
    )?;

    Ok(())
}

/// Archetype 4: Structural rebar (`IFCREINFORCINGBAR`, `IfcSweptDiskSolid`).
fn gen_structural_rebar(sgen: &mut StepGen, rng: &mut SplitMix64) -> Result<(), std::fmt::Error> {
    let bar_len = rng.range(3.0, 6.0);
    let radius = rng.range(0.008, 0.016);

    // 1. Straight longitudinal rebar.
    let p0 = sgen.pt3(0.0, 0.0, 0.05)?;
    let p1 = sgen.pt3(bar_len, 0.0, 0.05)?;
    let poly1 = sgen.alloc();
    writeln!(sgen.buf, "#{poly1}=IFCPOLYLINE((#{p0},#{p1}));")?;
    let disk1 = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{disk1}=IFCSWEPTDISKSOLID(#{poly1},{:.6},$,$,$);",
        sgen.s(radius)
    )?;
    let pds1 = sgen.body_pds("AdvancedSweptSolid", &[disk1])?;
    let pl1 = sgen.placement(StepGen::STOREY_PL_ID, 0.0, 0.0, 0.0)?;
    sgen.add_element("IFCREINFORCINGBAR", "Rebar-Main", pl1, pds1, "RB-01", true)?;

    // 2. L-bent starter bar.
    let q0 = sgen.pt3(0.0, 0.25, 0.05)?;
    let q1 = sgen.pt3(bar_len * 0.6, 0.25, 0.05)?;
    let q2 = sgen.pt3(bar_len * 0.6, 0.25, 0.65)?;
    let poly2 = sgen.alloc();
    writeln!(sgen.buf, "#{poly2}=IFCPOLYLINE((#{q0},#{q1},#{q2}));")?;
    let disk2 = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{disk2}=IFCSWEPTDISKSOLID(#{poly2},{:.6},$,$,$);",
        sgen.s(radius)
    )?;
    let pds2 = sgen.body_pds("AdvancedSweptSolid", &[disk2])?;
    let pl2 = sgen.placement(StepGen::STOREY_PL_ID, 0.0, 0.0, 0.0)?;
    sgen.add_element("IFCREINFORCINGBAR", "Rebar-L", pl2, pds2, "RB-02", true)?;

    // 3. U-stirrup rebar.
    let r0 = sgen.pt3(0.5, 0.0, 0.45)?;
    let r1 = sgen.pt3(0.5, 0.0, 0.05)?;
    let r2 = sgen.pt3(0.5, 0.30, 0.05)?;
    let r3 = sgen.pt3(0.5, 0.30, 0.45)?;
    let poly3 = sgen.alloc();
    writeln!(sgen.buf, "#{poly3}=IFCPOLYLINE((#{r0},#{r1},#{r2},#{r3}));")?;
    let disk3 = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{disk3}=IFCSWEPTDISKSOLID(#{poly3},{:.6},$,$,$);",
        sgen.s(0.006)
    )?;
    let pds3 = sgen.body_pds("AdvancedSweptSolid", &[disk3])?;
    let pl3 = sgen.placement(StepGen::STOREY_PL_ID, 0.0, 0.0, 0.0)?;
    sgen.add_element("IFCREINFORCINGBAR", "Stirrup-1", pl3, pds3, "RB-03", true)?;

    Ok(())
}

/// Archetype 5: MEP HVAC & piping (`IFCDUCTSEGMENT`, `IFCPIPESEGMENT`, `IFCDUCTFITTING`,
/// `IFCAIRTERMINAL`).
fn gen_mep_hvac_piping(sgen: &mut StepGen, rng: &mut SplitMix64) -> Result<(), std::fmt::Error> {
    let run_len = rng.range(3.0, 6.0);

    // 1. Rectangular hollow HVAC duct segment.
    let duct_prof = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{duct_prof}=IFCRECTANGLEHOLLOWPROFILEDEF(.AREA.,'Duct600x300',$,{:.6},{:.6},{:.6},$,$);",
        sgen.s(0.60),
        sgen.s(0.30),
        sgen.s(0.005)
    )?;
    let duct_solid = sgen.extrude_profile(duct_prof, run_len)?;
    let duct_pds = sgen.body_pds("SweptSolid", &[duct_solid])?;
    let duct_pl = sgen.placement_rotated(
        StepGen::STOREY_PL_ID,
        0.0,
        0.0,
        2.8,
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    )?;
    sgen.add_element(
        "IFCDUCTSEGMENT",
        "SupplyDuct-1",
        duct_pl,
        duct_pds,
        "M-01",
        true,
    )?;

    // 2. Circular hollow pipe segment.
    let pipe_prof = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{pipe_prof}=IFCCIRCLEHOLLOWPROFILEDEF(.AREA.,'DN100',$,{:.6},{:.6});",
        sgen.s(0.055),
        sgen.s(0.006)
    )?;
    let pipe_solid = sgen.extrude_profile(pipe_prof, run_len)?;
    let pipe_pds = sgen.body_pds("SweptSolid", &[pipe_solid])?;
    let pipe_pl = sgen.placement_rotated(
        StepGen::STOREY_PL_ID,
        0.0,
        1.2,
        2.6,
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    )?;
    sgen.add_element(
        "IFCPIPESEGMENT",
        "ChilledPipe-1",
        pipe_pl,
        pipe_pds,
        "P-01",
        true,
    )?;

    // 3. Duct fitting (90-degree elbow via SweptDiskSolid).
    let e0 = sgen.pt3(run_len, 0.0, 2.8)?;
    let e1 = sgen.pt3(run_len + 0.5, 0.0, 2.8)?;
    let e2 = sgen.pt3(run_len + 0.5, 0.5, 2.8)?;
    let elbow_poly = sgen.alloc();
    writeln!(sgen.buf, "#{elbow_poly}=IFCPOLYLINE((#{e0},#{e1},#{e2}));")?;
    let elbow_solid = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{elbow_solid}=IFCSWEPTDISKSOLID(#{elbow_poly},{:.6},{:.6},$,$);",
        sgen.s(0.18),
        sgen.s(0.17)
    )?;
    let fit_pds = sgen.body_pds("AdvancedSweptSolid", &[elbow_solid])?;
    let fit_pl = sgen.placement(StepGen::STOREY_PL_ID, 0.0, 0.0, 0.0)?;
    sgen.add_element("IFCDUCTFITTING", "Elbow-1", fit_pl, fit_pds, "DF-01", true)?;

    // 4. Air terminal diffuser.
    let term_pl = sgen.placement(StepGen::STOREY_PL_ID, run_len + 0.5, 0.5, 2.55)?;
    let term_pds = sgen.extrude_rect_pds(0.60, 0.60, 0.12)?;
    sgen.add_element(
        "IFCAIRTERMINAL",
        "Diffuser-1",
        term_pl,
        term_pds,
        "AT-01",
        true,
    )?;

    Ok(())
}

/// Archetype 6: Civil infrastructure (`IFC4X3_ADD2` `IFCALIGNMENT`, terrain
/// `IfcTriangulatedFaceSet`, `IfcMapConversion` geodetic shift).
fn gen_civil_infrastructure(
    sgen: &mut StepGen,
    rng: &mut SplitMix64,
) -> Result<[f64; 3], std::fmt::Error> {
    // Georeferencing: IfcProjectedCRS + IfcMapConversion (map unit in meters).
    let map_unit_id = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{map_unit_id}=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);"
    )?;
    let crs_id = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{crs_id}=IFCPROJECTEDCRS('EPSG:3375','GDM2000 / Peninsula RSO','GDM2000','NGVD','RSO','Peninsular Malaysia',#{map_unit_id});"
    )?;

    let easting = rng.range(400_000.0, 450_000.0);
    let northing = rng.range(300_000.0, 360_000.0);
    let ortho_h = rng.range(10.0, 80.0);
    let map_ang = rng.range(0.0, 0.5);
    let mc_id = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{mc_id}=IFCMAPCONVERSION(#{},#{crs_id},{easting:.6},{northing:.6},{ortho_h:.6},{:.12},{:.12},0.99984);",
        StepGen::CONTEXT_ID,
        map_ang.cos(),
        map_ang.sin()
    )?;

    // IFC4X3_ADD2 Alignment with horizontal + vertical segments.
    let align_id = sgen.alloc();
    let align_g = sgen.make_guid(align_id);
    writeln!(
        sgen.buf,
        "#{align_id}=IFCALIGNMENT('{align_g}',$,'Highway-1',$,$,$,$,.USERDEFINED.);"
    )?;
    let horiz_id = sgen.alloc();
    let horiz_g = sgen.make_guid(horiz_id);
    writeln!(
        sgen.buf,
        "#{horiz_id}=IFCALIGNMENTHORIZONTAL('{horiz_g}',$,'Horiz',$,$,$,$);"
    )?;
    let vert_id = sgen.alloc();
    let vert_g = sgen.make_guid(vert_id);
    writeln!(
        sgen.buf,
        "#{vert_id}=IFCALIGNMENTVERTICAL('{vert_g}',$,'Vert',$,$,$,$);"
    )?;
    let nest_top = sgen.alloc();
    let nest_top_g = sgen.make_guid(nest_top);
    writeln!(
        sgen.buf,
        "#{nest_top}=IFCRELNESTS('{nest_top_g}',$,$,$,#{align_id},(#{horiz_id},#{vert_id}));"
    )?;

    let seg_len = rng.range(40.0, 120.0);
    let h_pt = sgen.pt2(0.0, 0.0)?;
    let h_geom = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{h_geom}=IFCALIGNMENTHORIZONTALSEGMENT($,$,#{h_pt},0.0,0.0,0.0,{:.6},$,.LINE.);",
        sgen.s(seg_len)
    )?;
    let h_seg = sgen.alloc();
    let h_seg_g = sgen.make_guid(h_seg);
    writeln!(
        sgen.buf,
        "#{h_seg}=IFCALIGNMENTSEGMENT('{h_seg_g}',$,'H1',$,$,$,$,#{h_geom});"
    )?;
    let nest_h = sgen.alloc();
    let nest_h_g = sgen.make_guid(nest_h);
    writeln!(
        sgen.buf,
        "#{nest_h}=IFCRELNESTS('{nest_h_g}',$,$,$,#{horiz_id},(#{h_seg}));"
    )?;

    let v_geom = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{v_geom}=IFCALIGNMENTVERTICALSEGMENT($,$,0.0,{:.6},{:.6},0.02,0.02,$,.CONSTANTGRADIENT.);",
        sgen.s(seg_len),
        sgen.s(2.0)
    )?;
    let v_seg = sgen.alloc();
    let v_seg_g = sgen.make_guid(v_seg);
    writeln!(
        sgen.buf,
        "#{v_seg}=IFCALIGNMENTSEGMENT('{v_seg_g}',$,'V1',$,$,$,$,#{v_geom});"
    )?;
    let nest_v = sgen.alloc();
    let nest_v_g = sgen.make_guid(nest_v);
    writeln!(
        sgen.buf,
        "#{nest_v}=IFCRELNESTS('{nest_v_g}',$,$,$,#{vert_id},(#{v_seg}));"
    )?;

    // Terrain mesh via IfcTriangulatedFaceSet (3x3 grid = 8 CCW upward triangles).
    let pts_id = sgen.alloc();
    write!(sgen.buf, "#{pts_id}=IFCCARTESIANPOINTLIST3D((")?;
    for gy in 0..3_usize {
        for gx in 0..3_usize {
            let idx = gy * 3 + gx;
            if idx > 0 {
                sgen.buf.push(',');
            }
            let x = (gx as f64) * 10.0;
            let y = (gy as f64) * 10.0;
            let z = rng.range(0.0, 1.5);
            write!(
                sgen.buf,
                "({:.6},{:.6},{:.6})",
                sgen.s(x),
                sgen.s(y),
                sgen.s(z)
            )?;
        }
    }
    writeln!(sgen.buf, "));")?;

    let tfs_id = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{tfs_id}=IFCTRIANGULATEDFACESET(#{pts_id},$,.F.,((1,2,5),(1,5,4),(2,3,6),(2,6,5),(4,5,8),(4,8,7),(5,6,9),(5,9,8)),$);"
    )?;
    let terrain_pds = sgen.body_pds("Tessellation", &[tfs_id])?;
    let terrain_pl = sgen.placement(StepGen::STOREY_PL_ID, 0.0, 0.0, 0.0)?;
    sgen.add_element(
        "IFCGEOGRAPHICELEMENT",
        "TerrainPatch-1",
        terrain_pl,
        terrain_pds,
        "TR-01",
        true,
    )?;

    Ok([easting, northing, ortho_h])
}

/// Archetype 7: Instanced mega-assemblies (`IfcMappedItem` + `IfcRepresentationMap` with 100–500
/// instances sharing 1–4 prototypes).
fn gen_instanced_mega_assembly(
    sgen: &mut StepGen,
    rng: &mut SplitMix64,
    variant: usize,
) -> Result<(usize, usize), std::fmt::Error> {
    let num_protos = (variant % 4) + 1;
    let num_instances = 100 + variant * 44; // 100..=496 instances

    let mut map_ids = Vec::with_capacity(num_protos);
    for p_idx in 0..num_protos {
        let r = rng.range(0.015, 0.04) + (p_idx as f64) * 0.005;
        let h = rng.range(0.06, 0.14);
        let prof = sgen.alloc();
        writeln!(
            sgen.buf,
            "#{prof}=IFCCIRCLEPROFILEDEF(.AREA.,'Proto{p_idx}',$,{:.6});",
            sgen.s(r)
        )?;
        let solid = sgen.extrude_profile(prof, h)?;
        let rep = sgen.alloc();
        writeln!(
            sgen.buf,
            "#{rep}=IFCSHAPEREPRESENTATION(#{},'Body','SweptSolid',(#{solid}));",
            StepGen::CONTEXT_ID
        )?;
        let map = sgen.alloc();
        writeln!(sgen.buf, "#{map}=IFCREPRESENTATIONMAP(#7,#{rep});")?;
        map_ids.push(map);
    }

    for i in 0..num_instances {
        let map_id = map_ids[i % num_protos];
        let gx = (i % 25) as f64 * 0.6;
        let gy = (i / 25) as f64 * 0.6;
        let gz = 1.0 + ((i % 3) as f64) * 0.15;
        let pt = sgen.pt3(gx, gy, gz)?;
        let tf = sgen.alloc();
        writeln!(
            sgen.buf,
            "#{tf}=IFCCARTESIANTRANSFORMATIONOPERATOR3D($,$,#{pt},1.,$);"
        )?;
        let mi = sgen.alloc();
        writeln!(sgen.buf, "#{mi}=IFCMAPPEDITEM(#{map_id},#{tf});")?;
        let pds = sgen.body_pds("MappedRepresentation", &[mi])?;
        let prod_id = sgen.alloc();
        let prod_g = sgen.make_guid(prod_id);
        writeln!(
            sgen.buf,
            "#{prod_id}=IFCMECHANICALFASTENER('{prod_g}',$,'Bolt-{i}',$,$,#{},#{pds},'MF-{i}',$,$);",
            StepGen::STOREY_PL_ID
        )?;
        sgen.record_product(prod_id, prod_g, true);
    }

    Ok((num_protos, num_instances))
}

/// Archetype 8: Y-axis & `'Axis'`-only fallback walls.
fn gen_axis_fallback_walls(
    sgen: &mut StepGen,
    rng: &mut SplitMix64,
) -> Result<(), std::fmt::Error> {
    let wall_len = rng.range(4.0, 7.0);
    let wall_thk = rng.range(0.18, 0.28);
    let wall_h = rng.range(2.6, 3.4);

    // Wall 1: Y-axis aligned wall with material layer thickness and Qto height.
    let p0 = sgen.pt3(0.0, 0.0, 0.0)?;
    let p1 = sgen.pt3(0.0, wall_len, 0.0)?;
    let poly1 = sgen.alloc();
    writeln!(sgen.buf, "#{poly1}=IFCPOLYLINE((#{p0},#{p1}));")?;
    let pds1 = sgen.shape_pds("Axis", "Curve2D", &[poly1])?;
    let pl1 = sgen.placement(StepGen::STOREY_PL_ID, 0.0, 0.0, 0.0)?;
    let w1 = sgen.add_element("IFCWALL", "YAxisWall-1", pl1, pds1, "AW-01", true)?;

    let layer = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{layer}=IFCMATERIALLAYER($,{:.6},.F.,$,$,$,$);",
        sgen.s(wall_thk)
    )?;
    let lset = sgen.alloc();
    writeln!(sgen.buf, "#{lset}=IFCMATERIALLAYERSET((#{layer}),'W', $);")?;
    let luse = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{luse}=IFCMATERIALLAYERSETUSAGE(#{lset},.AXIS2.,.POSITIVE.,{:.6},$);",
        sgen.s(-0.5 * wall_thk)
    )?;
    let rmat = sgen.alloc();
    let rmat_g = sgen.make_guid(rmat);
    writeln!(
        sgen.buf,
        "#{rmat}=IFCRELASSOCIATESMATERIAL('{rmat_g}',$,$,$,(#{w1}),#{luse});"
    )?;

    let qlen = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{qlen}=IFCQUANTITYLENGTH('Height',$,$,{:.6},$);",
        sgen.s(wall_h)
    )?;
    let qset = sgen.alloc();
    let qset_g = sgen.make_guid(qset);
    writeln!(
        sgen.buf,
        "#{qset}=IFCELEMENTQUANTITY('{qset_g}',$,'Qto_WallBaseQuantities',$,$,(#{qlen}));"
    )?;
    let rprop = sgen.alloc();
    let rprop_g = sgen.make_guid(rprop);
    writeln!(
        sgen.buf,
        "#{rprop}=IFCRELDEFINESBYPROPERTIES('{rprop_g}',$,$,$,(#{w1}),#{qset});"
    )?;

    // Wall 2: L-shaped `'Axis'`-only IfcWallStandardCase (uses default fallback thickness/height).
    let q0 = sgen.pt3(4.0, 0.0, 0.0)?;
    let q1 = sgen.pt3(4.0, wall_len * 0.7, 0.0)?;
    let q2 = sgen.pt3(4.0 + wall_len * 0.5, wall_len * 0.7, 0.0)?;
    let poly2 = sgen.alloc();
    writeln!(sgen.buf, "#{poly2}=IFCPOLYLINE((#{q0},#{q1},#{q2}));")?;
    let pds2 = sgen.shape_pds("Axis", "Curve2D", &[poly2])?;
    let pl2 = sgen.placement(StepGen::STOREY_PL_ID, 0.0, 0.0, 0.0)?;
    sgen.add_element(
        "IFCWALLSTANDARDCASE",
        "AxisLWall-2",
        pl2,
        pds2,
        "AW-02",
        true,
    )?;

    Ok(())
}

/// Archetype 9: Inverted-winding open shells & roofs (`DiagnosticReason::WindingNormalized`).
fn gen_inverted_winding_shells(
    sgen: &mut StepGen,
    rng: &mut SplitMix64,
) -> Result<(), std::fmt::Error> {
    let w = rng.range(4.0, 8.0);
    let d = rng.range(3.0, 6.0);
    let ridge_h = rng.range(0.6, 1.4);

    // Inverted open-shell roof (CW when viewed from +Z => geometric normals point -Z).
    let pts1 = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{pts1}=IFCCARTESIANPOINTLIST3D((({:.6},{:.6},{:.6}),({:.6},{:.6},{:.6}),({:.6},{:.6},{:.6}),({:.6},{:.6},{:.6}),({:.6},{:.6},{:.6}),({:.6},{:.6},{:.6})));",
        sgen.s(0.0),
        sgen.s(0.0),
        sgen.s(3.0),
        sgen.s(w * 0.5),
        sgen.s(0.0),
        sgen.s(3.0 + ridge_h),
        sgen.s(w),
        sgen.s(0.0),
        sgen.s(3.0),
        sgen.s(0.0),
        sgen.s(d),
        sgen.s(3.0),
        sgen.s(w * 0.5),
        sgen.s(d),
        sgen.s(3.0 + ridge_h),
        sgen.s(w),
        sgen.s(d),
        sgen.s(3.0),
    )?;
    // Deliberately CW (downward) triangle index tuples.
    let tfs1 = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{tfs1}=IFCTRIANGULATEDFACESET(#{pts1},$,.F.,((1,5,2),(1,4,5),(2,6,3),(2,5,6)),$);"
    )?;
    let roof_pds = sgen.body_pds("Tessellation", &[tfs1])?;
    let roof_pl = sgen.placement(StepGen::STOREY_PL_ID, 0.0, 0.0, 0.0)?;
    sgen.add_element(
        "IFCROOF",
        "InvertedRoof-1",
        roof_pl,
        roof_pds,
        "IR-01",
        true,
    )?;

    // Inverted open-shell slab (CW when viewed from +Z).
    let pts2 = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{pts2}=IFCCARTESIANPOINTLIST3D((({:.6},{:.6},0.),({:.6},{:.6},0.),({:.6},{:.6},0.),({:.6},{:.6},0.)));",
        sgen.s(0.0),
        sgen.s(0.0),
        sgen.s(w),
        sgen.s(0.0),
        sgen.s(w),
        sgen.s(d),
        sgen.s(0.0),
        sgen.s(d),
    )?;
    let tfs2 = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{tfs2}=IFCTRIANGULATEDFACESET(#{pts2},$,.F.,((1,3,2),(1,4,3)),$);"
    )?;
    let slab_pds = sgen.body_pds("Tessellation", &[tfs2])?;
    let slab_pl = sgen.placement(StepGen::STOREY_PL_ID, 0.0, 0.0, 0.0)?;
    sgen.add_element(
        "IFCSLAB",
        "InvertedSlab-1",
        slab_pl,
        slab_pds,
        "IS-01",
        true,
    )?;

    Ok(())
}

/// Archetype 10: Unmapped proxies with `'Box'` fallback (`DiagnosticReason::ProxyFallback`) plus
/// empty-shape cases verifying zero silent drops.
fn gen_proxies_and_empty_shapes(
    sgen: &mut StepGen,
    rng: &mut SplitMix64,
) -> Result<(), std::fmt::Error> {
    let bx = rng.range(0.8, 2.5);
    let by = rng.range(0.8, 2.5);
    let bz = rng.range(0.8, 2.5);

    // 1. Proxy with 'Box' IfcBoundingBox representation only -> ProxyFallback.
    let corner = sgen.pt3(0.0, 0.0, 0.0)?;
    let bbox = sgen.alloc();
    writeln!(
        sgen.buf,
        "#{bbox}=IFCBOUNDINGBOX(#{corner},{:.6},{:.6},{:.6});",
        sgen.s(bx),
        sgen.s(by),
        sgen.s(bz)
    )?;
    let box_pds = sgen.shape_pds("Box", "BoundingBox", &[bbox])?;
    let pl1 = sgen.placement(StepGen::STOREY_PL_ID, 0.0, 0.0, 0.0)?;
    sgen.add_element(
        "IFCBUILDINGELEMENTPROXY",
        "BoxProxy-1",
        pl1,
        box_pds,
        "PX-01",
        true,
    )?;

    // 2. Proxy with empty 'Body' representation -> skipped with EmptyGeometry diagnostic.
    let empty_pds = sgen.shape_pds("Body", "Brep", &[])?;
    let pl2 = sgen.placement(StepGen::STOREY_PL_ID, 3.0, 0.0, 0.0)?;
    sgen.add_element(
        "IFCBUILDINGELEMENTPROXY",
        "EmptyProxy-2",
        pl2,
        empty_pds,
        "PX-02",
        true,
    )?;

    // 3. Proxy with ignored 'FootPrint' representation only -> skipped with
    //    UnsupportedRepresentation diagnostic.
    let fp0 = sgen.pt2(0.0, 0.0)?;
    let fp1 = sgen.pt2(1.0, 0.0)?;
    let fp_poly = sgen.alloc();
    writeln!(sgen.buf, "#{fp_poly}=IFCPOLYLINE((#{fp0},#{fp1}));")?;
    let fp_pds = sgen.shape_pds("FootPrint", "Curve2D", &[fp_poly])?;
    let pl3 = sgen.placement(StepGen::STOREY_PL_ID, 6.0, 0.0, 0.0)?;
    sgen.add_element(
        "IFCBUILDINGELEMENTPROXY",
        "FootPrintProxy-3",
        pl3,
        fp_pds,
        "PX-03",
        true,
    )?;

    Ok(())
}

fn check_mesh_valid(mesh: &TriMesh) {
    assert!(!mesh.is_empty(), "tessellated mesh must not be empty");
    let v_len = mesh.verts.len();
    for v in &mesh.verts {
        assert!(
            v[0].is_finite() && v[1].is_finite() && v[2].is_finite(),
            "mesh vertex must be finite"
        );
    }
    for tri in &mesh.tris {
        assert!((tri[0] as usize) < v_len);
        assert!((tri[1] as usize) < v_len);
        assert!((tri[2] as usize) < v_len);
    }
}

fn net_normal_z(mesh: &TriMesh) -> f64 {
    let mut sum_z = 0.0_f64;
    for &[a, b, c] in &mesh.tris {
        let p0 = mesh.verts[a as usize];
        let p1 = mesh.verts[b as usize];
        let p2 = mesh.verts[c as usize];
        let ux = p1[0] - p0[0];
        let uy = p1[1] - p0[1];
        let vx = p2[0] - p0[0];
        let vy = p2[1] - p0[1];
        sum_z += ux * vy - uy * vx;
    }
    sum_z
}

fn run_model_case(params: &ModelParams) -> Result<(), Box<dyn std::error::Error>> {
    // Two-pass determinism check (STEP bytes + IfcGuid list).
    let model_a = generate_model(params)?;
    let model_b = generate_model(params)?;
    assert_eq!(
        model_a.bytes, model_b.bytes,
        "corpus generation must be byte-deterministic"
    );
    assert_eq!(
        model_a.expected_guids, model_b.expected_guids,
        "corpus IfcGuids must be deterministic across two passes"
    );

    let limits = ScanLimits::default();
    let config = TessellationConfig::default();

    let index = index_bytes(&model_a.bytes, &limits)?;
    assert_eq!(IfcSchemaVersion::from_header(&index.header)?, params.schema);

    let inverse = build_inverse_graph(&model_a.bytes, &index, &limits)?;
    let placements = build_placement_table_bytes(&model_a.bytes, &index, &limits)?;

    // Check deterministic IfcGuid parsing on sampled products (all products for small models,
    // first 16 for large instanced models to keep runtime crisp).
    for (eid, expected_guid) in model_a.expected_guids.iter().take(16) {
        let meta = extract_element_metadata(&model_a.bytes, &index, *eid)?;
        assert_eq!(meta.global_id.as_deref(), Some(expected_guid.as_str()));
        let parsed = IfcGuid::parse(expected_guid)?;
        assert_eq!(parsed.to_string(), *expected_guid);
    }

    let scene = tessellate_products_instanced_bytes(
        &model_a.bytes,
        &index,
        &inverse,
        &placements,
        &config,
        &limits,
    )?;

    // Universal zero-silent-drop invariants across all 100 models.
    let diag = &scene.diagnostics;
    assert!(diag.total_products > 0);
    assert_eq!(
        diag.tessellated_count + diag.skipped_count,
        diag.total_products,
        "every inspected product must be either tessellated or skipped"
    );
    assert!(
        diag.entries.len() >= diag.skipped_count,
        "every skipped product must emit a diagnostic entry (0 silent drops)"
    );

    for proto in &scene.protos {
        check_mesh_valid(&proto.mesh);
    }
    for (_, mesh) in &scene.unique_meshes {
        check_mesh_valid(mesh);
    }

    match params.archetype {
        Archetype::ArchWallsOpenings => {
            assert_eq!(diag.skipped_count, 0);
            assert_eq!(diag.tessellated_count, 6);
            assert_eq!(scene.unique_meshes.len(), 6);
        }
        Archetype::ArchSlabsRoofsStairs => {
            assert_eq!(diag.skipped_count, 0);
            assert_eq!(diag.tessellated_count, 4);
            assert_eq!(scene.unique_meshes.len(), 4);
        }
        Archetype::StructuralSteelFrames => {
            assert_eq!(diag.skipped_count, 0);
            assert_eq!(diag.tessellated_count, 6);
            assert_eq!(scene.unique_meshes.len(), 6);
        }
        Archetype::StructuralRebar => {
            assert_eq!(diag.skipped_count, 0);
            assert_eq!(diag.tessellated_count, 3);
            assert_eq!(scene.unique_meshes.len(), 3);
        }
        Archetype::MepHvacPiping => {
            assert_eq!(diag.skipped_count, 0);
            assert_eq!(diag.tessellated_count, 4);
            assert_eq!(scene.unique_meshes.len(), 4);
        }
        Archetype::CivilInfrastructure => {
            assert_eq!(diag.skipped_count, 0);
            assert_eq!(diag.tessellated_count, 1);
            let alignments = extract_alignments(&model_a.bytes, &index)?;
            assert_eq!(alignments.len(), 1);
            assert_eq!(alignments[0].horizontal.len(), 1);
            assert_eq!(alignments[0].vertical.len(), 1);

            let geo = extract_georeferencing_bytes(&model_a.bytes, &index, &limits)?
                .ok_or("missing georeferencing in civil infrastructure model")?;
            let origin_map = geo.local_to_map([0.0, 0.0, 0.0]);
            let expected_origin = model_a
                .expected_georef
                .ok_or("missing expected georef origin")?;
            assert!((origin_map[0] - expected_origin[0]).abs() < 1e-6);
            assert!((origin_map[1] - expected_origin[1]).abs() < 1e-6);
            assert!((origin_map[2] - expected_origin[2]).abs() < 1e-6);
        }
        Archetype::InstancedMegaAssembly => {
            assert_eq!(diag.skipped_count, 0);
            assert_eq!(scene.proto_count(), model_a.expected_protos);
            assert_eq!(scene.instance_count(), model_a.expected_instances);
            assert!(
                scene.proto_count() * 20 < scene.instance_count(),
                "expected proto_count ({}) << instance_count ({})",
                scene.proto_count(),
                scene.instance_count()
            );

            // Bit-for-bit parity check through tessellate_products_instanced_reader over a temp
            // BufReader<File>, cleaned up on drop.
            let guard = TempFileGuard::new(&format!(
                "ifcr_corpus_100_instanced_{}_{}.ifc",
                std::process::id(),
                params.variant
            ));
            {
                let mut file = File::create(&guard.path)?;
                file.write_all(&model_a.bytes)?;
                file.flush()?;
            }
            let file = File::open(&guard.path)?;
            let mut reader = BufReader::new(file);
            let r_index = index_reader(&mut reader, &limits)?;
            let r_inverse = build_inverse_graph_reader(&mut reader, &r_index, &limits)?;
            let r_placements = build_placement_table_reader(&mut reader, &r_index, &limits)?;
            let r_scene = tessellate_products_instanced_reader(
                &mut reader,
                &r_index,
                &r_inverse,
                &r_placements,
                &config,
                &limits,
            )?;
            assert_eq!(
                r_scene, scene,
                "streaming reader instanced scene must match byte-slice path bit-for-bit"
            );
        }
        Archetype::AxisFallbackWalls => {
            assert_eq!(diag.skipped_count, 0);
            assert_eq!(diag.tessellated_count, 2);
            let axis_count = diag
                .entries
                .iter()
                .filter(|e| e.reason == DiagnosticReason::AxisFallbackExtrusion)
                .count();
            assert_eq!(axis_count, 2);
        }
        Archetype::InvertedWindingShells => {
            assert_eq!(diag.skipped_count, 0);
            assert_eq!(diag.tessellated_count, 2);
            let norm_count = diag
                .entries
                .iter()
                .filter(|e| e.reason == DiagnosticReason::WindingNormalized)
                .count();
            assert_eq!(norm_count, 2);
            for (_, mesh) in &scene.unique_meshes {
                assert!(
                    net_normal_z(mesh) > 0.0,
                    "normalized open shell must have positive outward +Z orientation"
                );
            }
        }
        Archetype::ProxiesAndEmptyShapes => {
            let proxy_count = diag
                .entries
                .iter()
                .filter(|e| e.reason == DiagnosticReason::ProxyFallback)
                .count();
            assert_eq!(proxy_count, 1);
            assert_eq!(diag.tessellated_count, 1);
            assert_eq!(diag.skipped_count, 2);
            assert_eq!(diag.total_products, 3);
            assert!(diag.entries.len() >= diag.skipped_count);
        }
    }

    Ok(())
}

fn run_archetype(archetype: Archetype) -> Result<(), Box<dyn std::error::Error>> {
    for variant in 0..VARIANTS_PER_ARCHETYPE {
        let params = ModelParams::for_case(archetype, variant);
        run_model_case(&params)?;
    }
    Ok(())
}

#[test]
fn corpus_archetype_01_arch_walls_and_openings() -> Result<(), Box<dyn std::error::Error>> {
    run_archetype(Archetype::ArchWallsOpenings)
}

#[test]
fn corpus_archetype_02_arch_slabs_roofs_and_stairs() -> Result<(), Box<dyn std::error::Error>> {
    run_archetype(Archetype::ArchSlabsRoofsStairs)
}

#[test]
fn corpus_archetype_03_structural_steel_frames() -> Result<(), Box<dyn std::error::Error>> {
    run_archetype(Archetype::StructuralSteelFrames)
}

#[test]
fn corpus_archetype_04_structural_rebar() -> Result<(), Box<dyn std::error::Error>> {
    run_archetype(Archetype::StructuralRebar)
}

#[test]
fn corpus_archetype_05_mep_hvac_and_piping() -> Result<(), Box<dyn std::error::Error>> {
    run_archetype(Archetype::MepHvacPiping)
}

#[test]
fn corpus_archetype_06_civil_infrastructure() -> Result<(), Box<dyn std::error::Error>> {
    run_archetype(Archetype::CivilInfrastructure)
}

#[test]
fn corpus_archetype_07_instanced_mega_assemblies() -> Result<(), Box<dyn std::error::Error>> {
    run_archetype(Archetype::InstancedMegaAssembly)
}

#[test]
fn corpus_archetype_08_axis_fallback_walls() -> Result<(), Box<dyn std::error::Error>> {
    run_archetype(Archetype::AxisFallbackWalls)
}

#[test]
fn corpus_archetype_09_inverted_winding_shells() -> Result<(), Box<dyn std::error::Error>> {
    run_archetype(Archetype::InvertedWindingShells)
}

#[test]
fn corpus_archetype_10_proxies_and_empty_shapes() -> Result<(), Box<dyn std::error::Error>> {
    run_archetype(Archetype::ProxiesAndEmptyShapes)
}

#[test]
fn corpus_covers_100_models_across_all_schemas_and_units() {
    let mut total = 0_usize;
    let mut has_2x3 = false;
    let mut has_4 = false;
    let mut has_4x3 = false;
    let mut has_mm = false;
    let mut has_m = false;
    for archetype in Archetype::ALL {
        for variant in 0..VARIANTS_PER_ARCHETYPE {
            let p = ModelParams::for_case(archetype, variant);
            total += 1;
            match p.schema {
                IfcSchemaVersion::Ifc2x3 => has_2x3 = true,
                IfcSchemaVersion::Ifc4Add2Tc1 => has_4 = true,
                IfcSchemaVersion::Ifc4x3Add2 => has_4x3 = true,
            }
            if p.unit_mm {
                has_mm = true;
            } else {
                has_m = true;
            }
        }
    }
    assert_eq!(total, 100);
    assert!(has_2x3 && has_4 && has_4x3);
    assert!(has_mm && has_m);
}
