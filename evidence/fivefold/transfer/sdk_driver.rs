// Run one resident MuxRT SDK client and record client latency and actual write syscalls.
use muxrt::{Client, Request};
use serde_json::{json, Value};
use std::{io::{self, BufRead}, path::PathBuf, time::Instant};

fn writes() -> Result<u64, Box<dyn std::error::Error>> {
    let io = std::fs::read_to_string("/proc/self/io")?;
    Ok(io.lines().find_map(|line| line.strip_prefix("syscw: ")).ok_or("missing syscw")?.parse()?)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = Client(PathBuf::from(std::env::args_os().nth(1).ok_or("missing socket")?));
    for line in io::stdin().lock().lines() {
        let request: Request = serde_json::from_str(&line?)?;
        let before = writes()?;
        let started = Instant::now();
        let reply: Value = client.submit(&request)?;
        let elapsed = started.elapsed();
        let calls = writes()? - before;
        println!("{}", json!({"reply":reply,"client_s":elapsed.as_secs_f64(),"writes":calls}));
    }
    Ok(())
}
