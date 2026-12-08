import numpy as np
import pytest

torch = pytest.importorskip("torch")

from catan1v1.fast import vec  # noqa: E402
from catan1v1.rl import gpu  # noqa: E402
from catan1v1.rl.netbot import NpzNet  # noqa: E402


@pytest.mark.parametrize("arch", ["mlp", "mlpx", "graph"])
def test_numpy_export_matches_torch(arch, tmp_path):
    torch.manual_seed(0)
    net = gpu.make_net(arch, hidden=64, blocks=2, d=16, layers=2).to(gpu.DEV).eval()
    for m in net.modules():
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.normal_(m.weight, std=0.1)
    env = vec.VecEnv(32, rules=gpu.RULES, jv=True, base=gpu.EVAL_BASE)
    env.reset()
    for _ in range(40):
        env.step(env.all, env.heuristic(env.all, gpu.champion_params()))
    obs, mask, _ = env.observe()
    gpu.save(net, str(tmp_path / "n.pt"))
    with torch.no_grad():
        logits, v = net(
            torch.from_numpy(obs).to(gpu.DEV), torch.ones((32, vec.NUM_ACTIONS), dtype=torch.bool, device=gpu.DEV)
        )
    npz = NpzNet(str(tmp_path / "n.npz"))
    ln, vn = npz(obs)
    np.testing.assert_allclose(ln, logits.cpu().numpy(), atol=1e-4)
    np.testing.assert_allclose(vn, v.cpu().numpy(), atol=1e-4)
    np.testing.assert_allclose(npz(obs[3])[0], ln[3], atol=1e-4)
    assert gpu.load(str(tmp_path / "n.pt")).state_dict().keys() == net.state_dict().keys()
