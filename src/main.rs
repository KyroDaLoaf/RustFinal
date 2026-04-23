use rand::rng;
use rand::RngExt;
use std::{thread, time};

const WIDTH: usize = 61;
const HEIGHT: usize = 26;
const ACTIONS: usize = 5;
const OFFSET_STATES: usize = 31;
const DELTA_STATES: usize = 9;

const CENTER_OFFSET: i32 = 15;
const CENTER_DELTA: i32 = 4;

const TOTAL_EPISODES: usize = 20000;
const DRAW_EVERY: usize = 10;
const DELAY_MS: u64 = 120;

fn main() {
    let mut rng = rng();

    let mut q = [[[0.0f64; ACTIONS]; DELTA_STATES]; OFFSET_STATES];

    let learning_rate = 0.3;
    let discount = 0.95;
    let mut exploration = 1.0;

    let mut recent_rewards: Vec<f64> = Vec::new();
    let mut best_reward = f64::MIN;

    for episode in 0..TOTAL_EPISODES {
        let start_center = road_center(0);

        let mut car_x = (start_center as i32 + rng.random_range(-6..=6))
            .clamp(0, (WIDTH - 1) as i32) as usize;

        let mut episode_reward = 0.0;

        for y in 0..HEIGHT - 1 {
            let center = road_center(y);
            let next_center = road_center(y + 1);

            let offset_state = get_offset_state(car_x, center);
            let delta_state = get_delta_state(center, next_center);

            let action = if rng.random_range(0.0..1.0) < exploration {
                rng.random_range(0..ACTIONS)
            } else {
                best_action(&q, offset_state, delta_state)
            };

            car_x = move_car(car_x, action);

            let offset = (car_x as i32 - next_center as i32).abs();

            let reward = if offset == 0 {
                50.0
            } else if offset <= 1 {
                30.0
            } else if offset <= 3 {
                15.0
            } else if offset <= 5 {
                5.0
            } else {
                -60.0
            };

            episode_reward += reward;

            let next_next_center = road_center((y + 2).min(HEIGHT - 1));
            let next_offset_state = get_offset_state(car_x, next_center);
            let next_delta_state = get_delta_state(next_center, next_next_center);

            q[offset_state][delta_state][action] += learning_rate
                * (reward + discount * best_q(&q, next_offset_state, next_delta_state)
                    - q[offset_state][delta_state][action]);
        }

        recent_rewards.push(episode_reward);

        if recent_rewards.len() > 100 {
            recent_rewards.remove(0);
        }

        if episode_reward > best_reward {
            best_reward = episode_reward;
        }

        exploration *= 0.9995;

        if exploration < 0.02 {
            exploration = 0.02;
        }

        if episode % DRAW_EVERY == 0 {
            print!("\x1B[2J\x1B[1;1H");

            let avg_reward =
                recent_rewards.iter().sum::<f64>() / recent_rewards.len() as f64;

            println!("Self-Driving Car Learning a Smooth Road");
            println!("Episode: {} / {}", episode, TOTAL_EPISODES);
            println!("Exploration: {:.2}", exploration);
            println!("Average Reward Last 100: {:.2}", avg_reward);
            println!("Best Reward So Far: {:.2}", best_reward);
            println!();
            println!("C = learned car path");
            println!("| = road center");
            println!("# = road");
            println!(". = off-road");
            println!();

            draw(&q);

            println!();
            println!("Delay: {}ms", DELAY_MS);
            println!("Training... Press Ctrl+C to stop.");

            thread::sleep(time::Duration::from_millis(DELAY_MS));
        }
    }

    print!("\x1B[2J\x1B[1;1H");
    println!("Training Complete!");
    println!();
    draw(&q);
}

fn road_center(y: usize) -> usize {
    let wave = ((y as f64) * 0.25).sin() * 14.0;
    ((WIDTH as f64 / 2.0) + wave) as usize
}

fn action_to_move(action: usize) -> i32 {
    match action {
        0 => -2,
        1 => -1,
        2 => 0,
        3 => 1,
        4 => 2,
        _ => 0,
    }
}

fn move_car(x: usize, action: usize) -> usize {
    (x as i32 + action_to_move(action))
        .clamp(0, (WIDTH - 1) as i32) as usize
}

fn get_offset_state(car_x: usize, center: usize) -> usize {
    ((car_x as i32 - center as i32) + CENTER_OFFSET)
        .clamp(0, (OFFSET_STATES - 1) as i32) as usize
}

fn get_delta_state(center: usize, next_center: usize) -> usize {
    ((next_center as i32 - center as i32) + CENTER_DELTA)
        .clamp(0, (DELTA_STATES - 1) as i32) as usize
}

fn best_action(
    q: &[[[f64; ACTIONS]; DELTA_STATES]; OFFSET_STATES],
    offset_state: usize,
    delta_state: usize,
) -> usize {
    let mut best = 0;

    for a in 1..ACTIONS {
        if q[offset_state][delta_state][a] > q[offset_state][delta_state][best] {
            best = a;
        }
    }

    best
}

fn best_q(
    q: &[[[f64; ACTIONS]; DELTA_STATES]; OFFSET_STATES],
    offset_state: usize,
    delta_state: usize,
) -> f64 {
    q[offset_state][delta_state][best_action(q, offset_state, delta_state)]
}

fn draw(q: &[[[f64; ACTIONS]; DELTA_STATES]; OFFSET_STATES]) {
    let mut car_x = road_center(0);

    for y in 0..HEIGHT {
        let center = road_center(y);
        let next_center = road_center((y + 1).min(HEIGHT - 1));

        let offset_state = get_offset_state(car_x, center);
        let delta_state = get_delta_state(center, next_center);

        car_x = move_car(car_x, best_action(q, offset_state, delta_state));

        for x in 0..WIDTH {
            let road = (x as i32 - center as i32).abs() <= 5;

            if x == car_x {
                print!("C");
            } else if x == center {
                print!("|");
            } else if road {
                print!("#");
            } else {
                print!(".");
            }
        }

        println!();
    }
}