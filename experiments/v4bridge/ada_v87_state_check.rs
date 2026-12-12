//! rustc --edition=2024 --test ada_v87_state_check.rs -o v87-check && ./v87-check
#[path="ada_v86_cpu.rs"]
mod v86_cpu;
#[path="ada_v87_thread_cpu.rs"]
mod thread_cpu87;
#[path="ada_v87_trial.rs"]
mod trial87;
#[path="ada_v87_watchdog.rs"]
mod watchdog87;
#[path="ada_online_console.rs"]
mod console;
