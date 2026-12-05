use ifcr_step::StepValue;

use super::model::IfcModelBuilder;
use crate::error::SchemaError;
use crate::props::QuantityKind;

/// Typed `IfcValue` payload emitted inside `IFCPROPERTYSINGLEVALUE` via `StepValue::Typed`.
#[derive(Debug, Clone, PartialEq)]
pub enum PropertyValueSpec {
    /// `IFCBOOLEAN(.T. | .F.)`.
    Bool(bool),
    /// `IFCLOGICAL(.T. | .F. | .U.)`.
    Logical(Option<bool>),
    /// `IFCINTEGER(n)`.
    Integer(i64),
    /// `IFCREAL(v)`.
    Real(f64),
    /// `IFCLABEL('...')`.
    Label(String),
    /// `IFCTEXT('...')`.
    Text(String),
    /// `IFCIDENTIFIER('...')`.
    Identifier(String),
    /// Arbitrary typed select such as `IFCLENGTHMEASURE(3.0)`.
    Typed {
        /// IFC value type name (normalized to uppercase on write).
        type_name: String,
        /// Inner STEP value.
        value: StepValue,
    },
}

impl PropertyValueSpec {
    fn to_step_value(&self) -> Result<StepValue, SchemaError> {
        let typed = match self {
            Self::Bool(b) => StepValue::Typed {
                type_name: "IFCBOOLEAN".to_owned(),
                value: Box::new(StepValue::Enum(if *b { "T" } else { "F" }.to_owned())),
            },
            Self::Logical(l) => {
                let lit = match l {
                    Some(true) => "T",
                    Some(false) => "F",
                    None => "U",
                };
                StepValue::Typed {
                    type_name: "IFCLOGICAL".to_owned(),
                    value: Box::new(StepValue::Enum(lit.to_owned())),
                }
            }
            Self::Integer(n) => StepValue::Typed {
                type_name: "IFCINTEGER".to_owned(),
                value: Box::new(StepValue::Integer(*n)),
            },
            Self::Real(v) => {
                if !v.is_finite() {
                    return Err(SchemaError::InvalidAttribute {
                        entity_id: 0,
                        entity_type: "IFCPROPERTYSINGLEVALUE".to_owned(),
                        attr_index: 2,
                        detail: "property Real value must be finite",
                    });
                }
                StepValue::Typed {
                    type_name: "IFCREAL".to_owned(),
                    value: Box::new(StepValue::Real(*v)),
                }
            }
            Self::Label(s) => StepValue::Typed {
                type_name: "IFCLABEL".to_owned(),
                value: Box::new(StepValue::String(s.clone())),
            },
            Self::Text(s) => StepValue::Typed {
                type_name: "IFCTEXT".to_owned(),
                value: Box::new(StepValue::String(s.clone())),
            },
            Self::Identifier(s) => StepValue::Typed {
                type_name: "IFCIDENTIFIER".to_owned(),
                value: Box::new(StepValue::String(s.clone())),
            },
            Self::Typed { type_name, value } => {
                if type_name.trim().is_empty() {
                    return Err(SchemaError::InvalidAttribute {
                        entity_id: 0,
                        entity_type: "IFCPROPERTYSINGLEVALUE".to_owned(),
                        attr_index: 2,
                        detail: "typed property type_name must not be empty",
                    });
                }
                if let StepValue::Real(v) = value
                    && !v.is_finite()
                {
                    return Err(SchemaError::InvalidAttribute {
                        entity_id: 0,
                        entity_type: "IFCPROPERTYSINGLEVALUE".to_owned(),
                        attr_index: 2,
                        detail: "property Real value must be finite",
                    });
                }
                StepValue::Typed {
                    type_name: type_name.to_ascii_uppercase(),
                    value: Box::new(value.clone()),
                }
            }
        };
        Ok(typed)
    }
}

/// Input specification for one `IFCPROPERTYSINGLEVALUE` entry in an `IFCPROPERTYSET`.
#[derive(Debug, Clone, PartialEq)]
pub struct PropertySpec {
    /// Property identifier (`Name`).
    pub name: String,
    /// Optional human-readable `Description`.
    pub description: Option<String>,
    /// Optional typed `NominalValue`.
    pub nominal_value: Option<PropertyValueSpec>,
}

impl PropertySpec {
    /// Creates an `IFCBOOLEAN` single-value property.
    #[must_use]
    pub fn bool(name: impl Into<String>, value: bool) -> Self {
        Self::with_value(name, PropertyValueSpec::Bool(value))
    }

    /// Creates an `IFCLOGICAL` single-value property.
    #[must_use]
    pub fn logical(name: impl Into<String>, value: Option<bool>) -> Self {
        Self::with_value(name, PropertyValueSpec::Logical(value))
    }

    /// Creates an `IFCINTEGER` single-value property.
    #[must_use]
    pub fn integer(name: impl Into<String>, value: i64) -> Self {
        Self::with_value(name, PropertyValueSpec::Integer(value))
    }

    /// Creates an `IFCREAL` single-value property.
    #[must_use]
    pub fn real(name: impl Into<String>, value: f64) -> Self {
        Self::with_value(name, PropertyValueSpec::Real(value))
    }

    /// Creates an `IFCLABEL` single-value property.
    #[must_use]
    pub fn label(name: impl Into<String>, value: impl Into<String>) -> Self {
        Self::with_value(name, PropertyValueSpec::Label(value.into()))
    }

    /// Creates an `IFCTEXT` single-value property.
    #[must_use]
    pub fn text(name: impl Into<String>, value: impl Into<String>) -> Self {
        Self::with_value(name, PropertyValueSpec::Text(value.into()))
    }

    /// Creates an `IFCIDENTIFIER` single-value property.
    #[must_use]
    pub fn identifier(name: impl Into<String>, value: impl Into<String>) -> Self {
        Self::with_value(name, PropertyValueSpec::Identifier(value.into()))
    }

    /// Creates a single-value property with an explicit IFC measure or select type.
    #[must_use]
    pub fn typed(name: impl Into<String>, type_name: impl Into<String>, value: StepValue) -> Self {
        Self::with_value(
            name,
            PropertyValueSpec::Typed {
                type_name: type_name.into(),
                value,
            },
        )
    }

    /// Creates an unset (`NominalValue = $`) single-value property.
    #[must_use]
    pub fn null(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: None,
            nominal_value: None,
        }
    }

    /// Creates a single-value property wrapping `nominal_value`.
    #[must_use]
    pub fn with_value(name: impl Into<String>, nominal_value: PropertyValueSpec) -> Self {
        Self {
            name: name.into(),
            description: None,
            nominal_value: Some(nominal_value),
        }
    }

    /// Attaches an optional `Description` string.
    #[must_use]
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }
}

/// Input specification for one `IfcPhysicalSimpleQuantity` entry in an `IFCELEMENTQUANTITY`.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantitySpec {
    /// Quantity name (`Name`).
    pub name: String,
    /// Optional human-readable `Description`.
    pub description: Option<String>,
    /// Physical quantity category.
    pub kind: QuantityKind,
    /// Numeric value in model units.
    pub value: f64,
    /// Optional calculation `Formula`.
    pub formula: Option<String>,
}

impl QuantitySpec {
    /// Creates a [`QuantitySpec`] for `kind` and numeric `value`.
    #[must_use]
    pub fn new(name: impl Into<String>, kind: QuantityKind, value: f64) -> Self {
        Self {
            name: name.into(),
            description: None,
            kind,
            value,
            formula: None,
        }
    }

    /// Creates an `IFCQUANTITYLENGTH` specification.
    #[must_use]
    pub fn length(name: impl Into<String>, value: f64) -> Self {
        Self::new(name, QuantityKind::Length, value)
    }

    /// Creates an `IFCQUANTITYAREA` specification.
    #[must_use]
    pub fn area(name: impl Into<String>, value: f64) -> Self {
        Self::new(name, QuantityKind::Area, value)
    }

    /// Creates an `IFCQUANTITYVOLUME` specification.
    #[must_use]
    pub fn volume(name: impl Into<String>, value: f64) -> Self {
        Self::new(name, QuantityKind::Volume, value)
    }

    /// Creates an `IFCQUANTITYWEIGHT` specification.
    #[must_use]
    pub fn weight(name: impl Into<String>, value: f64) -> Self {
        Self::new(name, QuantityKind::Weight, value)
    }

    /// Creates an `IFCQUANTITYCOUNT` specification.
    #[must_use]
    pub fn count(name: impl Into<String>, value: f64) -> Self {
        Self::new(name, QuantityKind::Count, value)
    }

    /// Attaches an optional `Description` string.
    #[must_use]
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }

    /// Attaches an optional `Formula` string.
    #[must_use]
    pub fn with_formula(mut self, formula: impl Into<String>) -> Self {
        self.formula = Some(formula.into());
        self
    }
}

impl IfcModelBuilder {
    /// Emits `IFCPROPERTYSINGLEVALUE` records, wraps them in `IFCPROPERTYSET`, and attaches the
    /// set to `related_objects` via `IFCRELDEFINESBYPROPERTIES`. Returns the `IFCPROPERTYSET` `#id`.
    pub fn add_property_set(
        &mut self,
        name: Option<&str>,
        description: Option<&str>,
        related_objects: &[u64],
        properties: &[PropertySpec],
    ) -> Result<u64, SchemaError> {
        let related_list = self.check_ref_list(
            "IFCRELDEFINESBYPROPERTIES",
            4,
            related_objects,
            "RelatedObjects must not be empty",
        )?;
        if properties.is_empty() {
            return Err(SchemaError::InvalidAttribute {
                entity_id: 0,
                entity_type: "IFCPROPERTYSET".to_owned(),
                attr_index: 4,
                detail: "HasProperties must not be empty",
            });
        }

        let mut prop_refs = Vec::with_capacity(properties.len());
        for prop in properties {
            if prop.name.is_empty() {
                return Err(SchemaError::InvalidAttribute {
                    entity_id: 0,
                    entity_type: "IFCPROPERTYSINGLEVALUE".to_owned(),
                    attr_index: 0,
                    detail: "property Name must not be empty",
                });
            }
            let nominal = match &prop.nominal_value {
                Some(spec) => spec.to_step_value()?,
                None => StepValue::Null,
            };
            let prop_id = self.add_entity(
                "IFCPROPERTYSINGLEVALUE",
                vec![
                    StepValue::String(prop.name.clone()),
                    Self::opt_str(prop.description.as_deref()),
                    nominal,
                    StepValue::Null,
                ],
            )?;
            prop_refs.push(StepValue::EntityRef(prop_id));
        }

        let pset_guid = self.next_guid_val("IFCPROPERTYSET");
        let pset_id = self.add_entity(
            "IFCPROPERTYSET",
            vec![
                pset_guid,
                StepValue::Null,
                Self::opt_str(name),
                Self::opt_str(description),
                StepValue::List(prop_refs),
            ],
        )?;

        let _rel_id = self.add_rel(
            "IFCRELDEFINESBYPROPERTIES",
            related_list,
            StepValue::EntityRef(pset_id),
        )?;

        Ok(pset_id)
    }

    /// Emits `IFCQUANTITY*` records, wraps them in `IFCELEMENTQUANTITY`, and attaches the
    /// quantity set to `related_objects` via `IFCRELDEFINESBYPROPERTIES`. Returns the
    /// `IFCELEMENTQUANTITY` `#id`.
    pub fn add_element_quantity(
        &mut self,
        name: Option<&str>,
        method_of_measurement: Option<&str>,
        related_objects: &[u64],
        quantities: &[QuantitySpec],
    ) -> Result<u64, SchemaError> {
        let related_list = self.check_ref_list(
            "IFCRELDEFINESBYPROPERTIES",
            4,
            related_objects,
            "RelatedObjects must not be empty",
        )?;
        if quantities.is_empty() {
            return Err(SchemaError::InvalidAttribute {
                entity_id: 0,
                entity_type: "IFCELEMENTQUANTITY".to_owned(),
                attr_index: 5,
                detail: "Quantities must not be empty",
            });
        }

        let mut qty_refs = Vec::with_capacity(quantities.len());
        for qty in quantities {
            if qty.name.is_empty() {
                return Err(SchemaError::InvalidAttribute {
                    entity_id: 0,
                    entity_type: "IFCPHYSICALSIMPLEQUANTITY".to_owned(),
                    attr_index: 0,
                    detail: "quantity Name must not be empty",
                });
            }
            let type_name = quantity_type_name(qty.kind);
            if !qty.value.is_finite() {
                return Err(SchemaError::InvalidAttribute {
                    entity_id: 0,
                    entity_type: type_name.to_owned(),
                    attr_index: 3,
                    detail: "quantity value must be finite",
                });
            }
            let qty_id = self.add_entity(
                type_name,
                vec![
                    StepValue::String(qty.name.clone()),
                    Self::opt_str(qty.description.as_deref()),
                    StepValue::Null,
                    StepValue::Real(qty.value),
                    Self::opt_str(qty.formula.as_deref()),
                ],
            )?;
            qty_refs.push(StepValue::EntityRef(qty_id));
        }

        let qto_guid = self.next_guid_val("IFCELEMENTQUANTITY");
        let qto_id = self.add_entity(
            "IFCELEMENTQUANTITY",
            vec![
                qto_guid,
                StepValue::Null,
                Self::opt_str(name),
                StepValue::Null,
                Self::opt_str(method_of_measurement),
                StepValue::List(qty_refs),
            ],
        )?;

        let _rel_id = self.add_rel(
            "IFCRELDEFINESBYPROPERTIES",
            related_list,
            StepValue::EntityRef(qto_id),
        )?;

        Ok(qto_id)
    }
}

const fn quantity_type_name(kind: QuantityKind) -> &'static str {
    match kind {
        QuantityKind::Length => "IFCQUANTITYLENGTH",
        QuantityKind::Area => "IFCQUANTITYAREA",
        QuantityKind::Volume => "IFCQUANTITYVOLUME",
        QuantityKind::Weight => "IFCQUANTITYWEIGHT",
        QuantityKind::Count => "IFCQUANTITYCOUNT",
    }
}
