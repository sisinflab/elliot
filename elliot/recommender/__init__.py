"""
Module description:

"""


from .latent_factor_models import BPRMF, BPRMFBatch, WRMF, PureSVD, MF, FunkSVD, PMF, NonNegMF, FM, LogisticMF, \
    SVDpp, MF2020, iALS, MF2020Batch
from .unpersonalized import MostPop
from .autoencoders import MultiDAE, MultiVAE, EASER
from .knowledge_aware import KaHFMBatch, CKE, KGIN, KGRec
from .graph_based import NGCF, LightGCN, RP3beta
from .sequential import BERT4Rec, Caser, GRU4Rec, SASRec, gSASRec
from .visual_recommenders import VBPR
from .knn import ItemKNN, UserKNN, AttributeItemKNN, AttributeUserKNN
from .neural import NeuMF, GeneralizedMF, NAIS
from .content_based import VSM
from .algebric import SlopeOne
from .adversarial import AMF
from .gan import IRGAN
from .generic import ProxyRecommender

from .base_recommender import (
    AbstractRecommender,
    NumpyRecommender,
    TraditionalRecommender,
    TorchRecommender,
    PretrainMixin,
    GANMixin,
    GraphMixin,
    KnowledgeAwareMixin,
    ContextRecommender,
    SequentialRecommender
)
