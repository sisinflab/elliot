import pytest
import torch
import torch.nn.functional as F

from elliot.recommender.losses import BPRLoss, EmbLoss, GBCELoss, L2Loss, MultinomialLoss

from tests.recommender import params_bpr_loss_fail as p_bpr, params_gbce_loss_fail as p_gbce

pos_score = torch.tensor([2.0, 0.5, -1.0])
neg_score = torch.tensor([1.0, 0.5, 1.0])
# Two negatives per positive
neg_scores = torch.tensor([[1.0, 3.0], [0.5, 0.0], [1.0, -2.0]])


class TestBPRLoss:

    def test_single_negative(self):
        expected = -F.logsigmoid(pos_score - neg_score).mean()

        assert BPRLoss()(pos_score, neg_score).item() == pytest.approx(expected.item())

    def test_multiple_negatives(self):
        expected = -F.logsigmoid(pos_score.unsqueeze(-1) - neg_scores).mean()

        assert BPRLoss()(pos_score, neg_scores).item() == pytest.approx(expected.item())

    def test_sum_reduction(self):
        expected = -F.logsigmoid(pos_score - neg_score).sum()

        assert BPRLoss(reduction="sum")(pos_score, neg_score).item() == pytest.approx(expected.item())


class TestBPRLossFailures:

    @pytest.mark.parametrize("params", p_bpr["invalid"])
    def test_invalid_params(self, params):
        with pytest.raises(ValueError):
            BPRLoss(**params)


class TestGBCELoss:

    def test_regular_bce_without_calibration(self):
        # t = 0: the positive's sigmoid is not raised (beta = 1)
        expected = (F.softplus(-pos_score) + F.softplus(neg_scores).sum(dim=-1)) / 3

        loss = GBCELoss(neg_samples=2, num_items=10, t=0.0)(pos_score, neg_scores)

        assert loss.item() == pytest.approx(expected.mean().item())

    def test_full_calibration(self):
        # t = 1: beta is the negative sampling rate
        assert GBCELoss(neg_samples=2, num_items=11, t=1.0).beta == pytest.approx(0.2)


class TestGBCELossFailures:

    @pytest.mark.parametrize("params", p_gbce["invalid"])
    def test_invalid_params(self, params):
        with pytest.raises(ValueError):
            GBCELoss(**params)


class TestMultinomialLoss:

    def test_negative_log_likelihood(self):
        logits = torch.tensor([[1.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
        rows = torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        log_probs = F.log_softmax(logits, dim=1)
        expected = -(log_probs[0, 0] + log_probs[0, 1] + log_probs[1, 2]) / 2

        assert MultinomialLoss()(logits, rows).item() == pytest.approx(expected.item())


class TestL2Loss:

    def test_sum_of_squares(self):
        loss = L2Loss()(torch.tensor([[1.0, 2.0]]), torch.tensor([3.0]))

        assert loss.item() == pytest.approx(14.0)


class TestEmbLoss:

    def test_halved_and_averaged_over_the_batch(self):
        loss = EmbLoss()(torch.tensor([[1.0, 2.0], [0.0, 1.0]]), torch.tensor([[1.0], [1.0]]))

        assert loss.item() == pytest.approx(0.5 * 8.0 / 2)
