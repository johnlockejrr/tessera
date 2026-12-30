#[test]
#[should_panic(expected = "dev snap past snap")]
fn snap_at_overflow_panics() {
    crate::kv::snap_at(u64::MAX - 8, 8, 16);
}

#[test]
#[should_panic(expected = "kv upload past allocation")]
fn kv_upload_overflow_panics() {
    // Wrapping `off + len` passes a plain check in release.
    crate::paged::bound("kv upload", usize::MAX, 1, usize::MAX);
}

#[test]
fn trim_and_zero() {
    use crate::{device::Runner, kv::should_zero_alloc as z, tiny_test::*};
    use tessera_gpukit::backend::Backend::{Cuda, Intel, Metal, Rocm};
    use tessera_lower::{Plan, Slot};
    use tessera_run::{Run, held::Holds::*};
    for h in [Weights, Kept, Control, Other] {
        assert!(!z(Metal, h) && z(Cuda, h) && z(Rocm, h) && z(Intel, h));
    }
    let (_g, ctx) = lock_ctx();
    (ctx.state().unified, ctx.state().mapped) = (true, true);
    let mk = |k, s| {
        let mut p = Plan {
            id: Plan::fresh(),
            zones: vec![0, 0],
            buffers: vec![k, s],
            ..Plan::default()
        };
        p.kept = vec![(0, Slot::floats(0, k / 4))];
        p.kept_info = vec![kept_info(1, (k / 16) as u32, 4, 16)];
        std::sync::Arc::new(p)
    };
    let (dec, warm, big, sent) = (
        mk(4096, 1024),
        mk(4096, 2 << 20),
        mk(8192, 1024),
        vec![90; 4096],
    );
    let mut r = Runner::<TinyDevice>::new((*dec).clone(), &Default::default()).unwrap();
    r.held_mut().upload(dec.kept[0].1, &sent).unwrap();
    let _ = (
        r.replan_shared(warm.clone()).unwrap(),
        r.replan_shared(dec.clone()).unwrap(),
    );
    let c0 = ctx.state().compiles;
    r.trim_scratch().unwrap();
    assert_eq!((r.held().scratch_bytes(), ctx.state().compiles), (1024, c0));
    let _ = (
        r.replan_shared(warm).unwrap(),
        r.replan_shared(big.clone()).unwrap(),
    );
    assert_eq!(
        (
            r.held().scratch_bytes(),
            &r.held().bytes(big.kept[0].1).unwrap()[..4096]
        ),
        (1024, &sent[..])
    );
}
