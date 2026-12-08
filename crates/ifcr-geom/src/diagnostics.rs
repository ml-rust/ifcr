use std::fmt::{self, Write};

/// Categorized diagnostic reason emitted during IFC geometry tessellation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DiagnosticReason {
    /// Product shape contains an unsupported representation item or identifier.
    UnsupportedRepresentation,
    /// Swept solid or extrusion references an unsupported 2D profile definition.
    UnsupportedProfile,
    /// Product representation evaluated to zero triangles or degenerate geometry.
    EmptyGeometry,
    /// `IfcRelVoidsElement` references a missing or empty host or opening element.
    MissingHostOpening,
    /// `IfcWall` / `IfcWallStandardCase` wall prism was extruded from its `'Axis'` curve.
    AxisFallbackExtrusion,
    /// Open-shell triangle winding was normalized for consistent orientation or `+Z` facing.
    WindingNormalized,
    /// Element fell back to coarse proxy geometry (such as `'Box'` `IfcBoundingBox`).
    ProxyFallback,
}

impl DiagnosticReason {
    /// Returns a stable PascalCase label for copyable diagnostic reports.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UnsupportedRepresentation => "UnsupportedRepresentation",
            Self::UnsupportedProfile => "UnsupportedProfile",
            Self::EmptyGeometry => "EmptyGeometry",
            Self::MissingHostOpening => "MissingHostOpening",
            Self::AxisFallbackExtrusion => "AxisFallbackExtrusion",
            Self::WindingNormalized => "WindingNormalized",
            Self::ProxyFallback => "ProxyFallback",
        }
    }
}

impl fmt::Display for DiagnosticReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Single diagnostic entry recorded for an IFC product or geometry entity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportDiagnosticEntry {
    /// STEP `#id` of the affected entity.
    pub entity_id: u64,
    /// Uppercase STEP entity type name (e.g. `"IFCWALL"`).
    pub entity_type: String,
    /// Categorized reason for skipping, fallback, or normalization.
    pub reason: DiagnosticReason,
    /// Human-readable description of the diagnostic event.
    pub detail: String,
}

/// Structured summary of processed, instanced, and skipped products during IFC import.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ImportDiagnosticReport {
    /// Total number of `IfcProduct` shape records inspected.
    pub total_products: usize,
    /// Number of products that emitted tessellated geometry (unique or instanced).
    pub tessellated_count: usize,
    /// Number of `IfcMappedItem` instances emitted.
    pub instanced_count: usize,
    /// Number of inspected products skipped because no mesh geometry was produced.
    pub skipped_count: usize,
    /// Detailed per-entity diagnostic records (zero silent drops).
    pub entries: Vec<ImportDiagnosticEntry>,
}

impl ImportDiagnosticReport {
    /// Creates an empty [`ImportDiagnosticReport`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn push(
        &mut self,
        entity_id: u64,
        entity_type: impl Into<String>,
        reason: DiagnosticReason,
        detail: impl Into<String>,
    ) {
        self.entries.push(ImportDiagnosticEntry {
            entity_id,
            entity_type: entity_type.into(),
            reason,
            detail: detail.into(),
        });
    }

    /// Formats a deterministic, copy-paste-ready plain-text summary of counts and diagnostics.
    #[must_use]
    pub fn to_copyable_summary(&self) -> String {
        const MAX_LISTED_ENTRIES: usize = 500;
        let mut out = String::new();
        let _ = writeln!(out, "IFC Geometry Import Report");
        let _ = writeln!(out, "total_products: {}", self.total_products);
        let _ = writeln!(out, "tessellated_count: {}", self.tessellated_count);
        let _ = writeln!(out, "instanced_count: {}", self.instanced_count);
        let _ = writeln!(out, "skipped_count: {}", self.skipped_count);
        let _ = writeln!(out, "entries: {}", self.entries.len());

        if !self.entries.is_empty() {
            let ordered_reasons = [
                DiagnosticReason::UnsupportedRepresentation,
                DiagnosticReason::UnsupportedProfile,
                DiagnosticReason::EmptyGeometry,
                DiagnosticReason::MissingHostOpening,
                DiagnosticReason::AxisFallbackExtrusion,
                DiagnosticReason::WindingNormalized,
                DiagnosticReason::ProxyFallback,
            ];
            let mut counts = [0_usize; 7];
            for entry in &self.entries {
                let idx = match entry.reason {
                    DiagnosticReason::UnsupportedRepresentation => 0,
                    DiagnosticReason::UnsupportedProfile => 1,
                    DiagnosticReason::EmptyGeometry => 2,
                    DiagnosticReason::MissingHostOpening => 3,
                    DiagnosticReason::AxisFallbackExtrusion => 4,
                    DiagnosticReason::WindingNormalized => 5,
                    DiagnosticReason::ProxyFallback => 6,
                };
                counts[idx] += 1;
            }
            let _ = writeln!(out, "Breakdown:");
            for (reason, count) in ordered_reasons.into_iter().zip(counts) {
                if count > 0 {
                    let _ = writeln!(out, "  {reason}: {count}");
                }
            }
            let _ = writeln!(out, "Details:");
            for entry in self.entries.iter().take(MAX_LISTED_ENTRIES) {
                let _ = writeln!(
                    out,
                    "- #{} {} [{}]: {}",
                    entry.entity_id, entry.entity_type, entry.reason, entry.detail
                );
            }
            if self.entries.len() > MAX_LISTED_ENTRIES {
                let _ = writeln!(
                    out,
                    "... and {} more diagnostic entries",
                    self.entries.len() - MAX_LISTED_ENTRIES
                );
            }
        }
        out
    }
}
