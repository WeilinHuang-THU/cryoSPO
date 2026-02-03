from yacs.config import CfgNode as CN

_c = CN()

_c.common = CN()
_c.common.save_dir = './demo/'
_c.common.tmp_path = './demo/tmp/'
_c.common.gpu_ids = [0]
_c.common.rseed = 1
_c.common.norm = 'minMax'
_c.common.ang = [-30, 30]

_c.train_data = CN()
_c.train_data.data_path = './demo/filtered_tomogram.mrc'
_c.train_data.data_size = 64
_c.train_data.cropsize = 64

_c.test_data = CN()
_c.test_data.data_path = './demo/filtered_tomogram.mrc'
_c.test_data.output_path = './demo/test_output.mrc'
_c.test_data.valid = False
_c.test_data.tgt_path = './demo/filtered_specimen.mrc'
_c.test_data.cropsize = 128

_c.model_param = CN()
_c.model_param.batchnorm = 'in'
_c.model_param.channels = 64
_c.model_param.dropout = 0.3
_c.model_param.k = 1
_c.model_param.restore_weights = False
_c.model_param.restore_model_path = ''
_c.model_param.chkpoint_num = 0

_c.train_param = CN()
_c.train_param.epochs = 400
_c.train_param.batch_size = 8
_c.train_param.lr = 0.0004
_c.train_param.lr_rp = 0.0004
_c.train_param.update_interval = 40
_c.train_param.policy_interval = 10
_c.train_param.use_decay = False
_c.train_param.decay_rate = 0.995
_c.train_param.sigma = 0.0
_c.train_param.g_rot = 256

_c.policy_param = CN()
_c.policy_param.scheme = 'uniform'
_c.policy_param.spo_aplha = 0.2
_c.policy_param.spo_beta = 0.05
_c.policy_param.spoc_z_dim = 32
_c.policy_param.spoc_q_sigma = 10.0
_c.policy_param.spoc_div_D = 45.0
_c.policy_param.spoc_div_lam = 1.0
_c.policy_param.spoc_cov_C = 0.2
_c.policy_param.spoc_cov_mu = 3.0