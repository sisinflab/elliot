"""
Module description:

"""


from .base_recommender_model import BaseRecommenderModel

from .latent_factor_models import BPRMF, BPRMFBatch, WRMF, PureSVD, MF, FunkSVD, PMF, NonNegMF, FM, LogisticMF, \
    FFM, BPRSlim, Slim, CML, FISM, SVDpp, MF2020, iALS, MF2020Batch
from .unpersonalized import Random, MostPop
from .autoencoders import MultiDAE, MultiVAE, EASER
from .knowledge_aware import KaHFM, KaHFMBatch, KaHFMEmbeddings, CKE, KGIN, KGRec
from .graph_based import NGCF, LightGCN, RP3beta
from .sequential import BERT4Rec, Caser, GRU4Rec, SASRec, gSASRec
from .visual_recommenders import VBPR, DeepStyle, ACF, DVBPR, VNPR
from .knn import ItemKNN, UserKNN, AttributeItemKNN, AttributeUserKNN
from .neural import DeepFM, DMF, NeuMF, NFM, GeneralizedMF, NAIS, UserAutoRec, ItemAutoRec, ConvNeuMF, WideAndDeep, ConvMF, NPR
from .content_based import VSM
from .algebric import SlopeOne
from .adversarial import AMF, MSAPMF, AMR
from .gan import IRGAN, CFGAN
from .generic import ProxyRecommender

from .base_recommender import (
    AbstractRecommender,
    NumpyRecommender,
    TraditionalRecommender,
    TorchRecommender,
    PretrainMixin,
    GANMixin,
    GraphBasedMixin,
    KnowledgeAwareMixin,
    ContextRecommender,
    SequentialRecommender
)
from .base_trainer import (
    Trainer,
    TraditionalTrainer,
    GradientTrainer,
    PretrainTrainer,
    GANTrainer
)
