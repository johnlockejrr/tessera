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
    use tessera_gpukit::backend::Backend::*;
    use tessera_run::{Run, held::Holds::*};
    let ok = |h| !z(Metal, h) && z(Cuda, h) && z(Rocm, h) && z(Intel, h);
    assert!([Weights, Kept, Control, Other].into_iter().all(ok));
    let (_g, ctx) = lock_ctx();
    let _ = [ctx.state()].map(|mut s| (s.unified, s.mapped) = (true, true));
    let mk = |k, s| {
        let mut p = make_plan(vec![k, s], vec![]);
        p.kept = vec![(0, tessera_lower::Slot::floats(0, k / 4))];
        p.kept_info = vec![kept_info(1, (k / 16) as u32, 4, 16)];
        std::sync::Arc::new(p)
    };
    let (d, w, b) = (mk(4096, 1024), mk(4096, 2 << 20), mk(8192, 1024));
    let mut r = Runner::<TinyDevice>::new((*d).clone(), &Default::default()).unwrap();
    r.held_mut().upload(d.kept[0].1, &[90; 4096]).unwrap();
    let _ = [w.clone(), d.clone()].map(|p| r.replan_shared(p).unwrap());
    let c0 = ctx.state().compiles;
    r.trim_scratch().unwrap();
    assert_eq!((r.held().scratch_bytes(), ctx.state().compiles), (1024, c0));
    let _ = [w, b].map(|p| r.replan_shared(p).unwrap());
    assert!(r.held().scratch_bytes() == 1024 && r.held().bytes(d.kept[0].1).unwrap() == [90; 4096]);
}
