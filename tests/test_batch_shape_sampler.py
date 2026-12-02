from pfns.batch_shape_sampler import BatchShapeSamplerConfig


def test_batch_shapes_have_test_instances():
    sampler = BatchShapeSamplerConfig(max_seq_len=3)
    shapes = [sampler.sample_batch_shape(epoch=1, step=step) for step in range(200)]

    assert all(s.seq_len == 3 for s in shapes)
    assert {s.single_eval_pos for s in shapes} == {0, 1, 2}
