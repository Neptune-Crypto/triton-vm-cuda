//! A minimal wall-clock profiler with the interface of Triton VM's.

use std::cell::RefCell;
use std::time::Duration;
use std::time::Instant;

thread_local! {
    static STACK: RefCell<Vec<(&'static str, Instant)>> = const { RefCell::new(vec![]) };
    static LOG: RefCell<Vec<(usize, &'static str, Duration)>> = const { RefCell::new(vec![]) };
}

pub fn start(name: &'static str) {
    let depth = STACK.with_borrow_mut(|stack| {
        stack.push((name, Instant::now()));
        stack.len() - 1
    });
    LOG.with_borrow_mut(|log| log.push((depth, name, Duration::ZERO)));
}

pub fn stop(name: &'static str) {
    let (started, start) = STACK.with_borrow_mut(|stack| stack.pop().expect("nothing to stop"));
    assert_eq!(started, name, "can't stop tasks in disorder");
    let depth = STACK.with_borrow(Vec::len);
    LOG.with_borrow_mut(|log| {
        let entry = log
            .iter_mut()
            .rev()
            .find(|(d, n, t)| *d == depth && *n == name && t.is_zero())
            .unwrap();
        entry.2 = start.elapsed();
    });
}

/// The profile so far, as text. Clears the profile.
pub fn report() -> String {
    LOG.with_borrow_mut(|log| {
        let report = log
            .iter()
            .map(|(depth, name, time)| {
                let label = format!("{}{name}", "  ".repeat(*depth));
                format!("{label:<50} {:>10.2} ms\n", time.as_secs_f64() * 1e3)
            })
            .collect();
        log.clear();
        report
    })
}

#[macro_export]
macro_rules! profiler {
    (start $name:literal $(($cat:literal))?) => {
        $crate::profiler::start($name)
    };
    (stop $name:literal) => {
        $crate::profiler::stop($name)
    };
}
