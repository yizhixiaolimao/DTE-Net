
class Config:
    def __init__(self,task):
        if task == "synapse":
            self.base_dir = '/FM_data/cyf/CPS/Synapse_npy'
            self.save_dir = '/FM_data/cyf/CPS/Synapse_npy'
            self.patch_size = (64,96,96)
            self.num_cls = 14
            self.num_channels = 1
            self.n_filters = 64
            self.early_stop_patience = 1500
        elif task == "amos": # amos
            self.base_dir = '/FM_data/cyf/CPS/AMOS'
            self.save_dir = '/FM_data/cyf/CPS/AMOS'
            self.patch_size = (64, 96, 96)
            self.num_cls = 16
            self.num_channels = 1
            self.n_filters = 64
            self.early_stop_patience = 1500

