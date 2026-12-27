//! A scalar Gaussian random walk and an independent Beta-Bernoulli success model.
use std::collections::VecDeque;

type Result<T> = std::result::Result<T, &'static str>;
#[derive(Debug)]
pub struct Monitor {
    mean: f64,
    variance: f64,
    process: f64,
    noise: f64,
    threshold: f64,
    max_std: f64,
    min_reliability: f64,
    successes: u64,
    failures: u64,
    steps: u64,
    max_steps: u64,
    remaining: u64,
    retries: u32,
    max_retries: u32,
    history: VecDeque<String>,
    repeats: usize,
    stopped: Option<&'static str>,
}

#[derive(Debug)]
pub struct State {
    pub action: &'static str,
    pub reason: &'static str,
    pub mean: f64,
    pub std: f64,
    pub reliability: f64,
    pub steps: u64,
    pub remaining: u64,
}

pub struct Config {
    pub process: f64,
    pub noise: f64,
    pub threshold: f64,
    pub max_std: f64,
    pub min_reliability: f64,
    pub max_steps: u64,
    pub budget: u64,
    pub max_retries: u32,
    pub repeats: usize,
}

impl Monitor {
    pub fn new(c: Config) -> Result<Self> {
        if ![c.process, c.noise]
            .iter()
            .all(|v| (1e-12..=1.).contains(v))
            || ![c.threshold, c.min_reliability, c.max_std]
                .iter()
                .all(|v| (0.0..=1.).contains(v))
            || c.max_std == 0.
            || !(2..=10).contains(&c.repeats)
            || c.max_steps == 0
            || c.budget == 0
        {
            return Err("invalid noise, thresholds or limits");
        }
        Ok(Self {
            mean: 0.5,
            variance: 0.25,
            process: c.process,
            noise: c.noise,
            threshold: c.threshold,
            max_std: c.max_std,
            min_reliability: c.min_reliability,
            successes: 0,
            failures: 0,
            steps: 0,
            max_steps: c.max_steps,
            remaining: c.budget,
            retries: 0,
            max_retries: c.max_retries,
            history: VecDeque::new(),
            repeats: c.repeats,
            stopped: None,
        })
    }

    fn looped(&self) -> bool {
        let n = self.history.len();
        (1..=8.min(n / self.repeats)).any(|period| {
            (period..period * self.repeats)
                .all(|i| self.history[n - 1 - i] == self.history[n - 1 - i % period])
        })
    }

    fn reliability(&self) -> f64 {
        (self.successes as f64 + 1.) / (self.successes as f64 + self.failures as f64 + 2.)
    }

    fn state(&self, action: &'static str, reason: &'static str) -> State {
        State {
            action,
            reason,
            mean: self.mean,
            std: self.variance.sqrt(),
            reliability: self.reliability(),
            steps: self.steps,
            remaining: self.remaining,
        }
    }

    /// Reserve the proposed next step before it executes. Only accepted calls change the budget.
    pub fn step(
        &mut self,
        key: String,
        signal: Option<f64>,
        outcome: Option<bool>,
        cost: u64,
    ) -> Result<State> {
        if let Some(reason) = self.stopped {
            return Ok(self.state("stop", reason));
        }
        if key.trim().is_empty()
            || key.len() > 256
            || signal.is_some_and(|x| !(0.0..=1.).contains(&x))
        {
            return Err("invalid step key or signal");
        }
        if self.steps == self.max_steps {
            return Ok(self.stop("step_limit"));
        }
        if cost > self.remaining {
            return Ok(self.stop("budget"));
        }
        if self.history.len() >= 8 * self.repeats {
            self.history.pop_front();
        }
        self.history.push_back(key);
        if self.looped() {
            return Ok(self.stop("cycle"));
        }
        self.variance += self.process;
        if let Some(z) = signal {
            let k = self.variance / (self.variance + self.noise);
            self.mean += k * (z - self.mean);
            // Joseph form stays nonnegative even for a gain close to one.
            self.variance = (1. - k).powi(2) * self.variance + k * k * self.noise;
        }
        match outcome {
            Some(true) => self.successes += 1,
            Some(false) => self.failures += 1,
            None => {}
        }
        let reason = if self.variance.sqrt() > self.max_std {
            Some("uncertain")
        } else if self.mean < self.threshold {
            Some("low_signal")
        } else if self.reliability() < self.min_reliability {
            Some("low_reliability")
        } else {
            None
        };
        if let Some(problem) = reason {
            if self.retries >= self.max_retries {
                return Ok(self.stop(problem));
            }
            self.retries += 1;
            return Ok(self.state("retry", problem));
        }
        self.retries = 0;
        self.remaining -= cost;
        self.steps += 1;
        Ok(self.state("continue", "reserved"))
    }
    fn stop(&mut self, reason: &'static str) -> State {
        self.stopped = Some(reason);
        self.state("stop", reason)
    }
}
