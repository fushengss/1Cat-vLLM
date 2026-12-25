// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Unit tests for Stage 0 PP coordinator intermediate-stage disconnect detection and
// cancellable teardown watchdog.

use std::net::{Shutdown, TcpListener, TcpStream};
use std::time::{Duration, Instant};

use super::arm_teardown_watchdog;
use super::coordinator::PeerDisconnectWatcher;
use super::wire::read_frame;

fn tcp_pair() -> (TcpStream, TcpStream) {
    let lis = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = lis.local_addr().expect("local_addr");
    let client = TcpStream::connect(addr).expect("connect");
    let (server, _) = lis.accept().expect("accept");
    (server, client)
}

#[test]
fn intermediate_stage_disconnect_wakes_blocked_last_stage_read() {
    let (s1_coord, s1_peer) = tcp_pair();
    let (s2_coord, _s2_peer) = tcp_pair();
    let (s3_coord, _s3_peer) = tcp_pair();
    s3_coord
        .set_read_timeout(Some(Duration::from_secs(30)))
        .expect("set_read_timeout");

    let mut last_reader = s3_coord.try_clone().expect("clone last_sock");
    let peer_streams = vec![s1_coord, s2_coord, s3_coord];
    let watcher = PeerDisconnectWatcher::start(&peer_streams);

    let reader_handle = std::thread::spawn(move || read_frame(&mut last_reader));
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(watcher.failed_stage(), None);

    let t0 = Instant::now();
    // Simulate Stage 1 crashing / exiting while Stage 3 remains silent.
    drop(s1_peer);

    let res = reader_handle.join().expect("reader thread joined");
    let elapsed = t0.elapsed();
    assert!(
        res.is_err(),
        "blocked read_frame on Stage 3 should fail when Stage 1 disconnects"
    );
    assert!(
        elapsed < Duration::from_secs(2),
        "disconnect wakeup took too long: {elapsed:?}"
    );
    assert_eq!(watcher.failed_stage(), Some(1));

    watcher.stop();
    for s in &peer_streams {
        let _ = s.shutdown(Shutdown::Both);
    }
}

#[test]
fn clean_stop_ignores_peer_disconnect_without_marking_failure() {
    let (s1_coord, s1_peer) = tcp_pair();
    let (s2_coord, _s2_peer) = tcp_pair();
    let (s3_coord, _s3_peer) = tcp_pair();
    let peer_streams = vec![s1_coord, s2_coord, s3_coord];
    let watcher = PeerDisconnectWatcher::start(&peer_streams);

    watcher.stop();
    drop(s1_peer);
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(watcher.failed_stage(), None);

    for s in &peer_streams {
        let _ = s.shutdown(Shutdown::Both);
    }
}

#[test]
fn cancellable_teardown_watchdog_disarms_on_drop() {
    let wd = arm_teardown_watchdog(0, 1, 99);
    drop(wd);
    std::thread::sleep(Duration::from_millis(1200));
}
