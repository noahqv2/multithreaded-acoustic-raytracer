use std::f32::consts::PI;

use glam::Vec3;
use rand::RngExt;
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use serde::Deserialize;

use crate::geometry;
use crate::geometry::{Ray, Triangle};
use crate::materials::{Bands, BAND_COUNT};

const SPEED_OF_SOUND: f32 = 343.0;

#[derive(Deserialize)]
pub struct SimulationConfig {
    pub max_bounces: u32,
    pub min_pressure: f32,
    pub mic_radius: f32,
    pub mic_position: Vec3,
    pub rays_to_cast: u32,
    pub speaker_position: Vec3,
    pub wall_material: String,
}

// One arrival of a ray at the microphone.
pub struct Hit {
    pub delay: f32,
    pub pressures: Bands,
    pub direction: Vec3,
}

// Energy loss per reflection: pressure scales with sqrt(1 - absorption)
fn reflect_pressures(pressures: &mut Bands, absorption: &Bands) {
    for (pressure, alpha) in pressures.iter_mut().zip(absorption) {
        *pressure *= (1.0 - alpha).sqrt();
    }
}

fn is_inaudible(pressures: &Bands, min_pressure: f32) -> bool {
    pressures.iter().all(|pressure| *pressure < min_pressure)
}


// Generates a ray from the speaker with a uniformly random direction on the unit sphere.
fn generate_initial_ray(config: &SimulationConfig) -> Ray {
    let mut rng = rand::rng();
    let theta: f32 = rng.random_range(0.0..(2.0 * PI));
    let z: f32 = rng.random_range(-1.0..1.0);
    let r = (1.0_f32 - z * z).sqrt();

    let direction = Vec3::new(r * theta.cos(), r * theta.sin(), z).normalize();

    Ray {
        origin: config.speaker_position,
        direction,
    }
}


fn simulate_single_ray(
    initial_ray: Ray,
    triangles: &[Triangle],
    config: &SimulationConfig,
    hits: &mut Vec<Hit>
) {
    let mut current_ray = initial_ray;
    let mut total_distance = 0.0;
    let mut pressures = [1.0; BAND_COUNT];

    for _bounce in 0..config.max_bounces {
        if let Some((bounced_ray, absorption)) = cast_ray(&current_ray, triangles) {
            let start_point = current_ray.origin;
            let end_point = bounced_ray.origin;

            if geometry::check_mic_intersection(
                start_point, end_point,
                config.mic_position, config.mic_radius
            ) {
                let distance_to_mic = start_point.distance(config.mic_position);
                let total_distance_at_hit = total_distance + distance_to_mic;

                if total_distance_at_hit > 0.001 {
                    hits.push(Hit {
                        delay: total_distance_at_hit / SPEED_OF_SOUND,
                        pressures,
                        // Where the sound comes from: mic -> last reflection (or speaker)
                        direction: (start_point - config.mic_position).normalize_or_zero(),
                    });
                }
            }

            total_distance += start_point.distance(end_point);
            reflect_pressures(&mut pressures, &absorption);

            if is_inaudible(&pressures, config.min_pressure) {
                break;
            }

            current_ray = bounced_ray;
        } else {
            break;
        }
    }
}


// Runs the simulation in parallel; Rayon distributes the rays across all cores.
pub fn run_simulation_parallel(
    config: &SimulationConfig,
    triangles: &[Triangle]
) -> Vec<Hit> {
    (0..config.rays_to_cast)
        .into_par_iter()
        .fold(Vec::new, |mut hits, _| {
            simulate_single_ray(generate_initial_ray(config), triangles, config, &mut hits);
            hits
        })
        .reduce(Vec::new, |mut a, mut b| {
            a.append(&mut b);
            a
        })
}


// Returns the nearest triangle hit and its absorption, or None if no hit.
fn cast_ray(
    ray: &Ray,
    triangles: &[Triangle]
) -> Option<(Ray, Bands)> {
    let mut closest_bounced_ray: Option<(Ray, Bands)> = None;
    let mut shortest_distance = f32::MAX;

    for triangle in triangles {
        if let Some(bounced_ray) = geometry::check_intersection(ray, triangle) {
            let distance = ray.origin.distance(bounced_ray.origin);

            if distance < shortest_distance {
                shortest_distance = distance;
                closest_bounced_ray = Some((bounced_ray, triangle.absorption));
            }
        }
    }

    closest_bounced_ray
}


// Simulates a single ray and records its path points (for visualization only).
pub fn simulate_single_ray_visualisation(
    initial_ray: Ray,
    triangles: &[Triangle],
    config: &SimulationConfig,
    path_buffer: &mut Vec<Vec3>
) {
    path_buffer.clear();
    path_buffer.push(initial_ray.origin);

    let mut current_ray = initial_ray;
    let mut pressures = [1.0; BAND_COUNT];

    for _bounce in 0..config.max_bounces {
        if let Some((bounced_ray, absorption)) = cast_ray(&current_ray, triangles) {
            path_buffer.push(bounced_ray.origin);
            reflect_pressures(&mut pressures, &absorption);
            if is_inaudible(&pressures, config.min_pressure) {
                break;
            }
            current_ray = bounced_ray;
        } else {
            break;
        }
    }
}

// Runs visualization simulation for the given number of rays.
pub fn run_simulation_visualizer(
    rays_to_trace: u32,
    config: &SimulationConfig,
    triangles: &[Triangle]
) -> Vec<Vec<Vec3>> {
    let mut all_paths = Vec::with_capacity(rays_to_trace as usize);
    let mut temp_path = Vec::with_capacity(config.max_bounces as usize + 1);

    for _ in 0..rays_to_trace {
        let current_ray = generate_initial_ray(config);

        simulate_single_ray_visualisation(
            current_ray,
            triangles,
            config,
            &mut temp_path
        );

        all_paths.push(temp_path.clone());
    }

    all_paths
}


#[cfg(test)]
mod tests {
    use super::*;

    const ABSORPTION: Bands = [0.0, 0.19, 0.36, 0.51, 0.64, 1.0];

    // Two parallel walls at x = 0 and x = 10, large enough to act as endless planes.
    fn corridor() -> Vec<Triangle> {
        [0.0, 10.0]
            .map(|x| Triangle {
                v0: Vec3::new(x, -100.0, -100.0),
                v1: Vec3::new(x, 300.0, -100.0),
                v2: Vec3::new(x, -100.0, 300.0),
                absorption: ABSORPTION,
            })
            .into()
    }

    fn trace(max_bounces: u32) -> Vec<Hit> {
        let config = SimulationConfig {
            max_bounces,
            min_pressure: 0.001,
            mic_radius: 0.5,
            mic_position: Vec3::new(8.0, 0.0, 0.0),
            rays_to_cast: 1,
            speaker_position: Vec3::new(2.0, 0.0, 0.0),
            wall_material: String::from("unused"),
        };
        let ray = Ray { origin: config.speaker_position, direction: Vec3::X };
        let mut hits = Vec::new();
        simulate_single_ray(ray, &corridor(), &config, &mut hits);
        hits
    }

    #[test]
    fn direct_sound_is_unattenuated_and_comes_from_the_speaker() {
        let hits = trace(1);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].pressures, [1.0; BAND_COUNT]);
        assert_eq!(hits[0].direction, Vec3::NEG_X);
        assert!((hits[0].delay - 6.0 / SPEED_OF_SOUND).abs() < 1e-6);
    }

    #[test]
    fn each_reflection_damps_every_band_once() {
        let hits = trace(2);
        let expected = [1.0, 0.9, 0.8, 0.7, 0.6, 0.0];
        for (pressure, expected) in hits[1].pressures.iter().zip(expected) {
            assert!((pressure - expected).abs() < 1e-6);
        }
        assert_eq!(hits[1].direction, Vec3::X);
    }
}
