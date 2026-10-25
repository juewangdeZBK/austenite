


import torch


class Config:
    
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    
    TRAIN_INPUT_DIR = "./data/martensite"  
    TRAIN_TARGET_DIR = "./data/austenite"  
    VAL_INPUT_DIR = "./data/val/martensite"
    VAL_TARGET_DIR = "./data/val/austenite"

    CHECKPOINT_DIR = "./checkpoints"
    RESULT_DIR = "./results"

    
    IN_CHANNELS = 3  
    OUT_CHANNELS = 1  
    IMAGE_SIZE = 256
    FEATURES_GEN = 64
    FEATURES_DISC = 64

    
    BATCH_SIZE = 16  
    NUM_EPOCHS = 100
    LR_G = 2e-4  
    LR_D = 1e-4  
    BETA1 = 0.5
    BETA2 = 0.999
    NUM_WORKERS = 4

    
    
    LAMBDA_GAN = 1.0
    LAMBDA_BDY = 100.0
    W_BCE = 1.0
    W_DICE = 1.0
    W_L1 = 5.0  
    W_CLDICE = 0.2  
    FOCAL_ALPHA = 0.9
    FOCAL_GAMMA = 2.0
    
    USE_INPUT_GUIDE = True
    INPUT_GUIDE_GAIN = 2.5  
    INPUT_GUIDE_THRESHOLD = 0.35  
    INPUT_GUIDE_GAMMA = 2.0  
    INPUT_GUIDE_BLUR = 5  
    INPUT_GUIDE_NEG_RATIO = 0.25  
    
    INFER_THRESHOLD = 0.5
    INFER_LOW_THRESHOLD = 0.35  
    INFER_HIGH_THRESHOLD = 0.55  
    INFER_OVERLAP = 128  
    INFER_USE_TTA = True  
    POST_CLOSE_RADIUS = 1  
    POST_THIN = True  

    
    BOUNDARY_THRESHOLD = 128  

    
    INFER_THRESHOLD = 0.5  

    
    SAVE_EVERY = 40  
    VAL_EVERY = 5  
    
    VIS_EVERY = 50  
    VIS_NUM_SAMPLES = 4  
    VIS_DIR = "./results/training_vis"
    VIS_TRAIN_DIR = "./results/training_vis_train"  
    VIS_TRAIN_SAMPLES = True  

    USE_TENSORBOARD = False  
    TB_LOG_DIR = "./runs/exp1"

    CURVE_UPDATE_EVERY = 10  
