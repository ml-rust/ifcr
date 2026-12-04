//! buildingSMART Information Delivery Specification (IDS) validator.

/// Outcome of evaluating one IDS requirement against an IFC model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdsStatus {
    /// All required entities satisfy the specification.
    Pass,
    /// One or more entities fail the specification.
    Fail,
}

#[cfg(test)]
mod tests {
    use super::IdsStatus;

    #[test]
    fn ids_status_variants_are_distinct() {
        assert_ne!(IdsStatus::Pass, IdsStatus::Fail);
    }
}
