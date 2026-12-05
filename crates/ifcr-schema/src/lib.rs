//! Typed IFC4 and IFC4.3 ADD2 schema codecs, spatial/placement tables, georeferencing, and export.

mod crs;
mod error;
mod export;
mod guid;
mod placement;
mod props;
mod spatial;
mod step_access;
mod units;
mod version;

pub use crs::{
    Georeferencing, MapConversion, ProjectedCrs, extract_georeferencing_bytes,
    extract_georeferencing_reader, extract_georeferencing_with_units_bytes,
    extract_georeferencing_with_units_reader,
};
pub use error::SchemaError;
pub use export::{
    ElementArgs, IfcLengthUnit, IfcModelBuilder, IfcModelConfig, OpeningFillArgs, PropertySpec,
    PropertyValueSpec, QuantitySpec,
};
pub use guid::IfcGuid;
pub use placement::{
    NO_PARENT, PlacementTable, build_placement_table_bytes, build_placement_table_reader,
    build_placement_table_with_scale_bytes, build_placement_table_with_scale_reader,
};
pub use props::{
    ElementProperties, ElementQuantity, PropertyCache, PropertyEntry, PropertyScalar, PropertySet,
    PropertyValue, QuantityEntry, QuantityKind, extract_element_properties_bytes,
    extract_element_properties_cached_bytes, extract_element_properties_cached_reader,
    extract_element_properties_reader, extract_elements_properties_bytes,
    extract_elements_properties_reader,
};
pub use spatial::{
    NO_NODE, SpatialNodeKind, SpatialTree, build_spatial_tree_bytes, build_spatial_tree_reader,
};
pub use units::UnitContext;
pub use version::IfcSchemaVersion;
