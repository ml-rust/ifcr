//! Full IFC4.3 ADD2 STEP Part 21 round-trip integration test across `ifcr-step`,
//! `ifcr-schema`, `ifcr-geom`, and `ifcr-ids`.

use std::io::Cursor;

use ifcr::geom::{TessellationConfig, tessellate_products_bytes};
use ifcr::ids::{IdsEvalConfig, IdsLimits, IdsStatus, parse_ids_bytes, validate_ids_indexed_bytes};
use ifcr::schema::{
    ElementArgs, IfcModelBuilder, IfcModelConfig, IfcSchemaVersion, OpeningFillArgs,
    PropertyScalar, PropertySpec, PropertyValue, QuantityKind, QuantitySpec, SpatialNodeKind,
    UnitContext, build_placement_table_bytes, build_spatial_tree_bytes,
    extract_elements_properties_bytes,
};
use ifcr::step::{ScanLimits, build_inverse_graph, index_bytes};

#[test]
fn roundtrips_complete_ifc4x3_model_through_step_schema_geom_and_ids()
-> Result<(), Box<dyn std::error::Error>> {
    let mut model = IfcModelBuilder::new(IfcModelConfig::default())?;

    // Spatial hierarchy and nested 3D placements.
    let project = model.add_project("BridgeFacilityProject", Some("IFC4.3 ADD2 Round-Trip"))?;
    let site_pl = model.add_local_placement(None, [100.0, 200.0, 10.0], None, None)?;

    // Site TIN (`IfcTriangulatedFaceSet` with 0-based -> 1-based CoordIndex).
    let tin_verts = [
        [0.0, 0.0, 0.0],
        [20.0, 0.0, 0.0],
        [20.0, 20.0, 0.0],
        [0.0, 20.0, 2.0],
    ];
    let tin_tris = [[0_u32, 1, 2], [0, 2, 3]];
    let tin_tfs = model.add_triangulated_face_set(&tin_verts, &tin_tris, Some(false))?;
    let tin_shape = model.add_product_definition_shape("Body", "Tessellation", &[tin_tfs])?;
    let site = model.add_site(
        "MainSite",
        Some("Site with TIN"),
        Some(site_pl),
        Some(tin_shape),
        Some(10.0),
    )?;

    // Building rotated +90 deg CCW around Z relative to Site, shifted +10m along X.
    let bldg_pl = model.add_local_placement(
        Some(site_pl),
        [10.0, 0.0, 0.0],
        Some([0.0, 0.0, 1.0]),
        Some([0.0, 1.0, 0.0]),
    )?;
    let building = model.add_building(
        "BuildingA",
        Some("Main Building"),
        Some(bldg_pl),
        Some(10.0),
        Some(9.5),
    )?;

    // Storey elevated +3m along Building Z.
    let storey_pl = model.add_local_placement(Some(bldg_pl), [0.0, 0.0, 3.0], None, None)?;
    let storey = model.add_storey("Level 1", Some("Ground Floor"), Some(storey_pl), Some(3.0))?;

    model.add_rel_aggregates(project, &[site])?;
    model.add_rel_aggregates(site, &[building])?;
    model.add_rel_aggregates(building, &[storey])?;

    // Wall placed at (1, 2, 0) in Storey -> world translation (108, 201, 13).
    let wall_pl = model.add_local_placement(Some(storey_pl), [1.0, 2.0, 0.0], None, None)?;
    let wall_prof = model.add_rectangle_profile(Some("WallProfile"), None, 6.0, 0.3)?;
    let wall_solid = model.add_extruded_area_solid(wall_prof, None, [0.0, 0.0, 1.0], 3.0)?;
    let wall_shape = model.add_product_definition_shape("Body", "SweptSolid", &[wall_solid])?;
    let wall = model.add_wall(
        ElementArgs::new("Wall-01")
            .with_placement(wall_pl)
            .with_representation(wall_shape)
            .with_tag("W-01")
            .with_predefined_type("SOLIDWALL"),
    )?;

    // Opening 1 voided in Wall, filled by Door.
    let op_door_pl = model.add_local_placement(Some(wall_pl), [-1.5, 0.0, 0.0], None, None)?;
    let op_door_prof = model.add_rectangle_profile(None, None, 0.9, 0.3)?;
    let op_door_solid = model.add_extruded_area_solid(op_door_prof, None, [0.0, 0.0, 1.0], 2.1)?;
    let op_door_shape =
        model.add_product_definition_shape("Body", "SweptSolid", &[op_door_solid])?;
    let opening_door = model.add_opening(
        ElementArgs::new("Opening-Door")
            .with_placement(op_door_pl)
            .with_representation(op_door_shape)
            .with_tag("OP-D1")
            .with_predefined_type("OPENING"),
    )?;
    model.add_rel_voids_element(wall, opening_door)?;

    let door_pl = model.add_local_placement(Some(op_door_pl), [0.0, 0.0, 0.0], None, None)?;
    let door_prof = model.add_rectangle_profile(None, None, 0.9, 0.08)?;
    let door_solid = model.add_extruded_area_solid(door_prof, None, [0.0, 0.0, 1.0], 2.1)?;
    let door_shape = model.add_product_definition_shape("Body", "SweptSolid", &[door_solid])?;
    let door = model.add_door(
        OpeningFillArgs::new(
            ElementArgs::new("D-01")
                .with_placement(door_pl)
                .with_representation(door_shape)
                .with_tag("DR-01")
                .with_predefined_type("DOOR"),
        )
        .with_dimensions(2.1, 0.9)
        .with_style_type("SINGLE_SWING_LEFT"),
    )?;
    model.add_rel_fills_element(opening_door, door)?;

    // Opening 2 voided in Wall, filled by Window.
    let op_win_pl = model.add_local_placement(Some(wall_pl), [1.5, 0.0, 0.9], None, None)?;
    let op_win_prof = model.add_rectangle_profile(None, None, 1.5, 0.3)?;
    let op_win_solid = model.add_extruded_area_solid(op_win_prof, None, [0.0, 0.0, 1.0], 1.2)?;
    let op_win_shape = model.add_product_definition_shape("Body", "SweptSolid", &[op_win_solid])?;
    let opening_win = model.add_opening(
        ElementArgs::new("Opening-Window")
            .with_placement(op_win_pl)
            .with_representation(op_win_shape)
            .with_tag("OP-W1")
            .with_predefined_type("OPENING"),
    )?;
    model.add_rel_voids_element(wall, opening_win)?;

    let win_pl = model.add_local_placement(Some(op_win_pl), [0.0, 0.0, 0.0], None, None)?;
    let win_prof = model.add_rectangle_profile(None, None, 1.5, 0.1)?;
    let win_solid = model.add_extruded_area_solid(win_prof, None, [0.0, 0.0, 1.0], 1.2)?;
    let win_shape = model.add_product_definition_shape("Body", "SweptSolid", &[win_solid])?;
    let window = model.add_window(
        OpeningFillArgs::new(
            ElementArgs::new("W-01")
                .with_placement(win_pl)
                .with_representation(win_shape)
                .with_tag("WN-01")
                .with_predefined_type("WINDOW"),
        )
        .with_dimensions(1.2, 1.5)
        .with_style_type("SINGLE_PANEL"),
    )?;
    model.add_rel_fills_element(opening_win, window)?;

    // L-shaped Slab using `IfcArbitraryClosedProfileDef`.
    let slab_prof = model.add_arbitrary_closed_profile(
        Some("LSlabProfile"),
        &[
            [0.0, 0.0],
            [4.0, 0.0],
            [4.0, 2.0],
            [2.0, 2.0],
            [2.0, 4.0],
            [0.0, 4.0],
        ],
    )?;
    let slab_solid = model.add_extruded_area_solid(slab_prof, None, [0.0, 0.0, 1.0], 0.25)?;
    let slab_shape = model.add_product_definition_shape("Body", "SweptSolid", &[slab_solid])?;
    let slab = model.add_slab(
        ElementArgs::new("Slab-01")
            .with_placement(storey_pl)
            .with_representation(slab_shape)
            .with_tag("SL-01")
            .with_predefined_type("FLOOR"),
    )?;

    // Beam, Column, Stair, Roof.
    let beam_pl = model.add_local_placement(Some(storey_pl), [0.0, 0.0, 3.0], None, None)?;
    let beam_prof = model.add_rectangle_profile(None, None, 0.3, 0.5)?;
    let beam_solid = model.add_extruded_area_solid(beam_prof, None, [0.0, 0.0, 1.0], 5.0)?;
    let beam_shape = model.add_product_definition_shape("Body", "SweptSolid", &[beam_solid])?;
    let beam = model.add_beam(
        ElementArgs::new("Beam-01")
            .with_placement(beam_pl)
            .with_representation(beam_shape)
            .with_tag("BM-01")
            .with_predefined_type("BEAM"),
    )?;

    let col_pl = model.add_local_placement(Some(storey_pl), [4.0, 0.0, 0.0], None, None)?;
    let col_prof = model.add_rectangle_profile(None, None, 0.4, 0.4)?;
    let col_solid = model.add_extruded_area_solid(col_prof, None, [0.0, 0.0, 1.0], 3.0)?;
    let col_shape = model.add_product_definition_shape("Body", "SweptSolid", &[col_solid])?;
    let column = model.add_column(
        ElementArgs::new("Column-01")
            .with_placement(col_pl)
            .with_representation(col_shape)
            .with_tag("CL-01")
            .with_predefined_type("COLUMN"),
    )?;

    let stair_pl = model.add_local_placement(Some(storey_pl), [5.0, 1.0, 0.0], None, None)?;
    let stair_prof = model.add_rectangle_profile(None, None, 1.2, 3.0)?;
    let stair_solid = model.add_extruded_area_solid(stair_prof, None, [0.0, 0.0, 1.0], 3.0)?;
    let stair_shape = model.add_product_definition_shape("Body", "SweptSolid", &[stair_solid])?;
    let stair = model.add_stair(
        ElementArgs::new("Stair-01")
            .with_placement(stair_pl)
            .with_representation(stair_shape)
            .with_tag("ST-01")
            .with_predefined_type("STRAIGHT_RUN_STAIR"),
    )?;

    let roof_pl = model.add_local_placement(Some(storey_pl), [0.0, 0.0, 3.5], None, None)?;
    let roof_prof = model.add_rectangle_profile(None, None, 6.0, 4.0)?;
    let roof_solid = model.add_extruded_area_solid(roof_prof, None, [0.0, 0.0, 1.0], 0.3)?;
    let roof_shape = model.add_product_definition_shape("Body", "SweptSolid", &[roof_solid])?;
    let roof = model.add_roof(
        ElementArgs::new("Roof-01")
            .with_placement(roof_pl)
            .with_representation(roof_shape)
            .with_tag("RF-01")
            .with_predefined_type("FLAT_ROOF"),
    )?;

    // IFC4.3 Infrastructure alignment contained in Site.
    let align_pl = model.add_local_placement(Some(site_pl), [0.0, -5.0, 0.0], None, None)?;
    let alignment = model.add_alignment(
        ElementArgs::new("Alignment-01")
            .with_description("Access Road Centerline")
            .with_placement(align_pl)
            .with_predefined_type("USERDEFINED"),
    )?;

    model.add_rel_contained_in_spatial_structure(site, &[alignment])?;
    model.add_rel_contained_in_spatial_structure(
        storey,
        &[wall, door, window, slab, beam, column, stair, roof],
    )?;

    // Property sets and physical quantities.
    model.add_property_set(
        Some("Pset_WallCommon"),
        Some("Common wall properties"),
        &[wall],
        &[
            PropertySpec::bool("IsExternal", true),
            PropertySpec::real("ThermalTransmittance", 0.24),
            PropertySpec::label("Reference", "EW-01"),
            PropertySpec::text("FireRating", "REI 60"),
            PropertySpec::integer("LayerCount", 2),
            PropertySpec::logical("SmokeStop", None),
        ],
    )?;
    model.add_element_quantity(
        Some("Qto_WallBaseQuantities"),
        Some("BaseQuantities"),
        &[wall],
        &[
            QuantitySpec::length("Length", 6.0),
            QuantitySpec::area("NetSideArea", 15.1).with_formula("L*H - Openings"),
            QuantitySpec::volume("NetVolume", 4.53),
            QuantitySpec::weight("GrossWeight", 10872.0),
            QuantitySpec::count("LayerCount", 2.0),
        ],
    )?;
    model.add_property_set(
        Some("Pset_DoorCommon"),
        None,
        &[door],
        &[
            PropertySpec::bool("IsExternal", true),
            PropertySpec::bool("FireExit", false),
        ],
    )?;

    // Serialize to STEP SPF string and streaming writer, checking byte parity & uppercase `E`.
    let step_str = model.to_step_string()?;
    let mut streamed = Vec::new();
    model.write_step_to(Cursor::new(&mut streamed))?;
    assert_eq!(step_str.as_bytes(), streamed.as_slice());
    assert!(step_str.contains("1.E-5"));

    // 1. Re-index with `ifcr-step`.
    let limits = ScanLimits::default();
    let bytes = step_str.as_bytes();
    let index = index_bytes(bytes, &limits)?;
    let inverse = build_inverse_graph(bytes, &index, &limits)?;

    // 2. Schema version and SI unit context.
    assert_eq!(
        IfcSchemaVersion::from_header(&index.header)?,
        IfcSchemaVersion::Ifc4x3Add2
    );
    let units = UnitContext::from_bytes(bytes, &index, &limits)?;
    assert!((units.length_to_meters - 1.0).abs() < 1e-15);
    assert!((units.angle_to_radians - 1.0).abs() < 1e-15);

    // 3. Spatial tree: children, contained, openings.
    let spatial = build_spatial_tree_bytes(bytes, &index, &limits)?;
    let n_proj = spatial
        .node_by_entity_id(project)
        .ok_or("missing project node")?;
    let n_site = spatial.node_by_entity_id(site).ok_or("missing site node")?;
    let n_bldg = spatial
        .node_by_entity_id(building)
        .ok_or("missing building node")?;
    let n_storey = spatial
        .node_by_entity_id(storey)
        .ok_or("missing storey node")?;

    assert_eq!(spatial.kinds[n_proj as usize], SpatialNodeKind::Project);
    assert_eq!(spatial.kinds[n_site as usize], SpatialNodeKind::Site);
    assert_eq!(spatial.kinds[n_bldg as usize], SpatialNodeKind::Building);
    assert_eq!(
        spatial.kinds[n_storey as usize],
        SpatialNodeKind::BuildingStorey
    );
    assert_eq!(spatial.children(n_proj), &[n_site]);
    assert_eq!(spatial.children(n_site), &[n_bldg]);
    assert_eq!(spatial.children(n_bldg), &[n_storey]);
    assert_eq!(spatial.children(n_storey), &[] as &[u32]);

    let align_slot = index
        .ids()
        .binary_search(&alignment)
        .map_err(|_| "align slot")? as u32;
    assert_eq!(spatial.contained(n_site), &[align_slot]);

    let mut expected_storey_slots = Vec::new();
    for id in [wall, door, window, slab, beam, column, stair, roof] {
        let slot = index.ids().binary_search(&id).map_err(|_| "elem slot")? as u32;
        expected_storey_slots.push(slot);
    }
    expected_storey_slots.sort_unstable();
    assert_eq!(
        spatial.contained(n_storey),
        expected_storey_slots.as_slice()
    );

    let op_door_slot = index
        .ids()
        .binary_search(&opening_door)
        .map_err(|_| "op_door slot")? as u32;
    let op_win_slot = index
        .ids()
        .binary_search(&opening_win)
        .map_err(|_| "op_win slot")? as u32;
    let mut expected_openings = [op_door_slot, op_win_slot];
    expected_openings.sort_unstable();
    assert_eq!(spatial.openings_by_id(&index, wall), &expected_openings);

    // 4. Placement hierarchy and world matrix evaluation within 1e-12.
    let placements = build_placement_table_bytes(bytes, &index, &limits)?;
    let world = placements.eval_world_matrices_cpu();
    let wall_slot = placements
        .product_placement_slot(wall)
        .ok_or("missing wall placement slot")?;
    let expected_wall_world = [
        0.0, 1.0, 0.0, 0.0, //
        -1.0, 0.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        108.0, 201.0, 13.0, 1.0,
    ];
    for (actual, expected) in world[wall_slot as usize].iter().zip(expected_wall_world) {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }

    // 5. Properties & quantities extraction.
    let extracted =
        extract_elements_properties_bytes(bytes, &index, &inverse, &[wall, door], &limits)?;
    assert_eq!(extracted.len(), 2);

    let wall_props = &extracted[0];
    assert_eq!(wall_props.property_sets.len(), 1);
    assert_eq!(wall_props.quantities.len(), 1);
    let pset = &wall_props.property_sets[0];
    assert_eq!(pset.name.as_deref(), Some("Pset_WallCommon"));
    assert_eq!(pset.properties.len(), 6);
    assert_eq!(
        pset.properties[0].value,
        PropertyValue::Single(Some(PropertyScalar::Bool(true)))
    );
    assert_eq!(
        pset.properties[1].value,
        PropertyValue::Single(Some(PropertyScalar::Real(0.24)))
    );
    assert_eq!(
        pset.properties[2].value,
        PropertyValue::Single(Some(PropertyScalar::String("EW-01".to_owned())))
    );
    assert_eq!(
        pset.properties[3].value,
        PropertyValue::Single(Some(PropertyScalar::String("REI 60".to_owned())))
    );
    assert_eq!(
        pset.properties[4].value,
        PropertyValue::Single(Some(PropertyScalar::Integer(2)))
    );
    assert_eq!(
        pset.properties[5].value,
        PropertyValue::Single(Some(PropertyScalar::Logical(None)))
    );

    let qto = &wall_props.quantities[0];
    assert_eq!(qto.name.as_deref(), Some("Qto_WallBaseQuantities"));
    assert_eq!(qto.quantities.len(), 5);
    assert_eq!(qto.quantities[0].kind, QuantityKind::Length);
    assert!((qto.quantities[0].value - 6.0).abs() < 1e-12);
    assert_eq!(qto.quantities[1].kind, QuantityKind::Area);
    assert!((qto.quantities[1].value - 15.1).abs() < 1e-12);
    assert_eq!(qto.quantities[2].kind, QuantityKind::Volume);
    assert_eq!(qto.quantities[3].kind, QuantityKind::Weight);
    assert_eq!(qto.quantities[4].kind, QuantityKind::Count);

    let door_props = &extracted[1];
    assert_eq!(door_props.property_sets.len(), 1);
    assert_eq!(
        door_props.property_sets[0].name.as_deref(),
        Some("Pset_DoorCommon")
    );

    // 6. Geometry tessellation via `ifcr-geom`.
    let chunk = tessellate_products_bytes(
        bytes,
        &index,
        &inverse,
        &placements,
        &TessellationConfig::default(),
        &limits,
    )?;
    assert!(chunk.triangle_count() > 0);
    assert!(chunk.vertex_count() > 0);

    let expected_aabbs: [(u64, [f32; 6]); 11] = [
        (site, [0.0, 0.0, 0.0, 20.0, 20.0, 2.0]),
        (wall, [-3.0, -0.15, 0.0, 3.0, 0.15, 3.0]),
        (opening_door, [-0.45, -0.15, 0.0, 0.45, 0.15, 2.1]),
        (door, [-0.45, -0.04, 0.0, 0.45, 0.04, 2.1]),
        (opening_win, [-0.75, -0.15, 0.0, 0.75, 0.15, 1.2]),
        (window, [-0.75, -0.05, 0.0, 0.75, 0.05, 1.2]),
        (slab, [0.0, 0.0, 0.0, 4.0, 4.0, 0.25]),
        (beam, [-0.15, -0.25, 0.0, 0.15, 0.25, 5.0]),
        (column, [-0.2, -0.2, 0.0, 0.2, 0.2, 3.0]),
        (stair, [-0.6, -1.5, 0.0, 0.6, 1.5, 3.0]),
        (roof, [-3.0, -2.0, 0.0, 3.0, 2.0, 0.3]),
    ];
    assert_eq!(chunk.element_count(), expected_aabbs.len());

    for (elem_id, expected_aabb) in expected_aabbs {
        let pos = chunk
            .element_ids
            .iter()
            .position(|&id| id == elem_id)
            .ok_or("missing tessellated element")?;
        let actual_aabb = &chunk.aabbs_f32[pos * 6..(pos + 1) * 6];
        for (a, e) in actual_aabb.iter().zip(expected_aabb.iter()) {
            assert!(
                (a - e).abs() < 1e-5,
                "element #{elem_id} AABB mismatch: {a} != {e}"
            );
        }
    }

    // 7. IDS 1.0 specification validation via `ifcr-ids`.
    let ids_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<ids xmlns="http://standards.buildingsmart.org/IDS" xmlns:xs="http://www.w3.org/2001/XMLSchema">
  <specifications>
    <specification name="WallCompliance" ifcVersion="IFC4X3_ADD2">
      <applicability minOccurs="1" maxOccurs="unbounded">
        <entity>
          <name><simpleValue>IFCWALL</simpleValue></name>
          <predefinedType><simpleValue>SOLIDWALL</simpleValue></predefinedType>
        </entity>
      </applicability>
      <requirements>
        <property dataType="IFCBOOLEAN" cardinality="required">
          <propertySet><simpleValue>Pset_WallCommon</simpleValue></propertySet>
          <baseName><simpleValue>IsExternal</simpleValue></baseName>
          <value><simpleValue>true</simpleValue></value>
        </property>
        <property dataType="IFCREAL" cardinality="required">
          <propertySet><simpleValue>Pset_WallCommon</simpleValue></propertySet>
          <baseName><simpleValue>ThermalTransmittance</simpleValue></baseName>
          <value>
            <xs:restriction base="xs:double">
              <xs:minInclusive value="0.1"/>
              <xs:maxInclusive value="0.5"/>
            </xs:restriction>
          </value>
        </property>
        <property dataType="IFCAREAMEASURE" cardinality="required">
          <propertySet><simpleValue>Qto_WallBaseQuantities</simpleValue></propertySet>
          <baseName><simpleValue>NetSideArea</simpleValue></baseName>
          <value>
            <xs:restriction base="xs:double">
              <xs:minExclusive value="10.0"/>
            </xs:restriction>
          </value>
        </property>
        <partOf relation="IFCRELCONTAINEDINSPATIALSTRUCTURE" cardinality="required">
          <entity><name><simpleValue>IFCBUILDINGSTOREY</simpleValue></name></entity>
        </partOf>
      </requirements>
    </specification>
    <specification name="DoorInOpening" ifcVersion="IFC4X3_ADD2">
      <applicability minOccurs="1" maxOccurs="unbounded">
        <entity>
          <name><simpleValue>IFCDOOR</simpleValue></name>
          <predefinedType><simpleValue>DOOR</simpleValue></predefinedType>
        </entity>
      </applicability>
      <requirements>
        <attribute cardinality="required">
          <name><simpleValue>Name</simpleValue></name>
          <value>
            <xs:restriction base="xs:string">
              <xs:pattern value="D-[0-9]{2}"/>
            </xs:restriction>
          </value>
        </attribute>
        <property dataType="IFCBOOLEAN" cardinality="required">
          <propertySet><simpleValue>Pset_DoorCommon</simpleValue></propertySet>
          <baseName><simpleValue>IsExternal</simpleValue></baseName>
          <value><simpleValue>true</simpleValue></value>
        </property>
        <partOf relation="IFCRELFILLSELEMENT" cardinality="required">
          <entity><name><simpleValue>IFCOPENINGELEMENT</simpleValue></name></entity>
        </partOf>
      </requirements>
    </specification>
    <specification name="OpeningsVoidWall" ifcVersion="IFC4X3_ADD2">
      <applicability minOccurs="1" maxOccurs="unbounded">
        <entity><name><simpleValue>IFCOPENINGELEMENT</simpleValue></name></entity>
      </applicability>
      <requirements>
        <partOf relation="IFCRELVOIDSELEMENT" cardinality="required">
          <entity><name><simpleValue>IFCWALL</simpleValue></name></entity>
        </partOf>
      </requirements>
    </specification>
    <specification name="AlignmentPresent" ifcVersion="IFC4X3_ADD2">
      <applicability minOccurs="1" maxOccurs="unbounded">
        <entity><name><simpleValue>IFCALIGNMENT</simpleValue></name></entity>
      </applicability>
      <requirements>
        <attribute cardinality="required">
          <name><simpleValue>Name</simpleValue></name>
          <value><simpleValue>Alignment-01</simpleValue></value>
        </attribute>
        <partOf relation="IFCRELCONTAINEDINSPATIALSTRUCTURE" cardinality="required">
          <entity><name><simpleValue>IFCSITE</simpleValue></name></entity>
        </partOf>
      </requirements>
    </specification>
  </specifications>
</ids>"#;

    let ids_doc = parse_ids_bytes(ids_xml, &IdsLimits::default())?;
    let report = validate_ids_indexed_bytes(
        bytes,
        &index,
        &inverse,
        Some(&spatial),
        &ids_doc,
        &limits,
        &IdsEvalConfig::default(),
    )?;
    assert_eq!(
        report.status,
        IdsStatus::Pass,
        "IDS failures: {:?}",
        report.specifications
    );
    assert_eq!(report.specifications.len(), 4);
    assert_eq!(report.specifications[0].passed_count, 1);
    assert_eq!(report.specifications[1].passed_count, 1);
    assert_eq!(report.specifications[2].passed_count, 2);
    assert_eq!(report.specifications[3].passed_count, 1);

    Ok(())
}
