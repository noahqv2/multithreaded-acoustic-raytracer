use std::collections::HashMap;

use serde::Deserialize;

pub const BAND_COUNT: usize = 6;

/// One value per frequency band, in the order of `center_freqs` in materials.json.
pub type Bands = [f32; BAND_COUNT];

// Embedded at compile time, so the binary also runs on nodes without the file.
const MATERIALS_JSON: &str = include_str!("../materials.json");

#[derive(Deserialize)]
struct Material {
    absorption: Bands,
}

#[derive(Deserialize)]
pub struct MaterialLibrary {
    pub center_freqs: Bands,
    materials: HashMap<String, Material>,
}

impl MaterialLibrary {
    pub fn load() -> Self {
        serde_json::from_str(MATERIALS_JSON).expect("materials.json is invalid")
    }

    pub fn absorption(&self, name: &str) -> Result<Bands, String> {
        self.materials
            .get(name)
            .map(|material| material.absorption)
            .ok_or_else(|| {
                let mut known: Vec<_> = self.materials.keys().cloned().collect();
                known.sort();
                format!("Unknown wall_material '{name}'. Available: {}", known.join(", "))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_material_has_its_absorption() {
        let library = MaterialLibrary::load();
        assert_eq!(
            library.absorption("concrete").unwrap(),
            [0.02, 0.03, 0.03, 0.03, 0.04, 0.07]
        );
    }

    #[test]
    fn unknown_material_lists_the_available_ones() {
        let error = MaterialLibrary::load().absorption("cardboard").unwrap_err();
        assert!(error.contains("cardboard") && error.contains("concrete"));
    }
}
