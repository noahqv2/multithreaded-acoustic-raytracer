use std::fs::File;
use std::io::BufWriter;

use glam::Vec3;
use serde::Serialize;
use crate::materials::Bands;
use crate::simulation::{Hit, SimulationConfig};

const SAMPLE_RATE: u32 = 44100;

#[derive(Serialize)]
struct OutputMetadata {
    sample_rate: u32,
    rays_cast: u32,
    rays_received: usize,
    wall_material: String,
    band_centers_hz: Bands,
}

#[derive(Serialize)]
struct OutputHits {
    delays_seconds: Vec<f32>,
    pressures: Vec<Bands>,
    directions: Vec<Vec3>,
}

#[derive(Serialize)]
struct IrOutput {
    metadata: OutputMetadata,
    hits: OutputHits,
}

#[derive(Serialize)]
pub struct VisualizerOutput {
    pub speaker: Vec3,
    pub mic: Vec3,
    pub mic_radius: f32,
    pub rays: Vec<Vec<Vec3>>,
}

pub fn export_results(
    hits: &[Hit],
    band_centers_hz: Bands,
    config: &SimulationConfig
) {
    let final_data = IrOutput {
        metadata: OutputMetadata {
            sample_rate: SAMPLE_RATE,
            rays_cast: config.rays_to_cast,
            rays_received: hits.len(),
            wall_material: config.wall_material.clone(),
            band_centers_hz,
        },
        hits: OutputHits {
            delays_seconds: hits.iter().map(|hit| hit.delay).collect(),
            pressures: hits.iter().map(|hit| hit.pressures).collect(),
            directions: hits.iter().map(|hit| hit.direction).collect(),
        },
    };

    let file = File::create("ir_output.json")
        .expect("Unable to create file");

    let writer = BufWriter::new(file);

    serde_json::to_writer(writer, &final_data)
        .expect("Unable to write JSON");

    println!(
        "Simulation done! Wrote {} hits to ir_output.json",
        final_data.metadata.rays_received
    );
}


pub fn export_visualisation_data(
    paths: Vec<Vec<Vec3>>,
    config: &SimulationConfig,
) {
    let final_data = VisualizerOutput {
        speaker: config.speaker_position,
        mic: config.mic_position,
        mic_radius: config.mic_radius,
        rays: paths,
    };

    let file = File::create("visualisation_data.json")
        .expect("Unable to create file");

    let writer = BufWriter::new(file);

    serde_json::to_writer_pretty(writer, &final_data)
        .expect("Unable to write JSON");

    println!("Exported visualisation_data.json!");
}