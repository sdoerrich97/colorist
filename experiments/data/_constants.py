"""
xAILab Bamberg
University of Bamberg

@description:
Constant values.
"""

# ============================================
# Mean and std
# ============================================
# Mean calculated from the training sets
NORMALIZATION_MEAN = {
    # Camelyon17WILDS (default dataset splits)
    "camelyon17wilds": (0.7440, 0.5895, 0.7214),

    # Epithelium-Stroma (dataset splits across datasets)
    "epistr": (0.7360, 0.5158, 0.8072),  # Train: NKI / Val: VGH / Test: IHC

    # Peripheral Blood (combines MLL23, Acevedo20 (for train/val), and Matek19 (test))
    "peripheral_blood": (0.7874, 0.6866, 0.7588),

    # bone marrow smears and peripheral blood smears
    "bone_marrow_smears_and_peripheral_blood": (0.5531, 0.4894, 0.7275),

    # Fitzpatrick17k (dataset splits across skin tones)
    "fitzpatrick17k": (0.6219, 0.4917, 0.4478),  # Train: 1,2 / Val: 3,4 / Test: 5,6

    # DDI (dataset splits across skin tones)
    "ddi": (0.1831, 0.1881, 0.1985),  # Train: 12 / Val: 34 / Test: 56

    # Retina (OOD: Train: APTOS+DeepDR / Val: IDRiD / Test: MESSIDOR-2)
    "retina": (0.3953, 0.2224, 0.0987),

    # MedMNIST 2D datasets
    "pathmnist": (0.7405, 0.5329, 0.7058),
    "chestmnist": (0.4979, 0.4979, 0.4979),
    "dermamnist": (0.7632, 0.5381, 0.5615),
    "octmnist": (0.1896, 0.1896, 0.1896),
    "pneumoniamnist": (0.5717, 0.5717, 0.5717),
    "retinamnist": (0.3945, 0.2416, 0.1453),
    "breastmnist": (0.3277, 0.3277, 0.3277),
    "bloodmnist": (0.7961, 0.6596, 0.6964),
    "tissuemnist": (0.1021, 0.1021, 0.1021),
    "organamnist": (0.4680, 0.4680, 0.4680),
    "organcmnist": (0.4942, 0.4942, 0.4942),
    "organsmnist": (0.4952, 0.4952, 0.4952),
}

# STD calculated from the training sets
NORMALIZATION_STD = {
    # Camelyon17WILDS (default dataset splits)
    "camelyon17wilds": (0.1787, 0.2131, 0.1721),

    # Epithelium-Stroma (dataset splits across datasets)
    "epistr": (0.1948, 0.2434, 0.1438),  # Train: NKI / Val: VGH / Test: IHC

    # Peripheral Blood (combines MLL23, Acevedo20 (for train/val), and Matek19 (test))
    "peripheral_blood": (0.2265, 0.2598, 0.0962),

    # bone marrow smears and peripheral blood smears
    "bone_marrow_smears_and_peripheral_blood": (0.2427, 0.283, 0.1777),

    # Fitzpatrick17k (dataset splits across skin tones)
    "fitzpatrick17k": (0.2279, 0.1982, 0.1991),  # Train: 1,2 / Val: 3,4 / Test: 5,6

    # DDI (dataset splits across skin tones)
    "ddi": (0.1831, 0.1881, 0.1985),  # Train: 12 / Val: 34 / Test: 56

    # Retina (OOD: Train: APTOS+DeepDR / Val: IDRiD / Test: MESSIDOR-2)
    "retina": (0.2806, 0.1649, 0.1091),

    # MedMNIST 2D datasets
    "pathmnist": (0.1651, 0.2174, 0.1574),
    "chestmnist": (0.2480, 0.2480, 0.2480),
    "dermamnist": (0.1368, 0.1587, 0.1769),
    "octmnist": (0.2148, 0.2148, 0.2148),
    "pneumoniamnist": (0.1770, 0.1770, 0.1770),
    "retinamnist": (0.3238, 0.2106, 0.1513),
    "breastmnist": (0.2194, 0.2194, 0.2194),
    "bloodmnist": (0.2265, 0.2598, 0.0962),
    "tissuemnist": (0.0989, 0.0989, 0.0989),
    "organamnist": (0.2876, 0.2876, 0.2876),
    "organcmnist": (0.2776, 0.2776, 0.2776),
    "organsmnist": (0.2769, 0.2769, 0.2769),
}

# ============================================
# Number of classes
# ============================================
NUM_CLASSES = {
    # Camelyon17WILDS
    "camelyon17wilds": 2,

    # Epithelium-Stroma
    "epistr": 2,

    # Peripheral Blood (combines MLL23, Acevedo20 (for train/val), and Matek19 (test))
    "peripheral_blood": 13,

    # bone marrow smears and peripheral blood smears
    "bone_marrow_smears_and_peripheral_blood": 13,

    # Fitzpatrick17k (Possible classification tasks: (3, 9, 114))
    "fitzpatrick17k": 3,

    # DDI
    "ddi": 2,

    # Retina (Diabetic Retinopathy grading: 0-4)
    "retina": 5,

    # MedMNIST 2D datasets (from MedMNIST INFO)
    "pathmnist": 9,        # Colon Pathology - 9 tissue types
    "chestmnist": 14,      # Chest X-Ray - 14 diseases (multi-label)
    "dermamnist": 7,       # Dermatoscopy - 7 skin diseases
    "octmnist": 4,         # Retinal OCT - 4 conditions
    "pneumoniamnist": 2,   # Chest X-Ray Pneumonia - binary
    "retinamnist": 5,      # Fundus Photography - 5 grades
    "breastmnist": 2,      # Breast Ultrasound - binary
    "bloodmnist": 8,       # Blood Cell Microscopy - 8 cell types
    "tissuemnist": 8,      # Kidney Cortex Microscopy - 8 tissue types
    "organamnist": 11,     # Abdominal CT - 11 organs
    "organcmnist": 11,     # Abdominal CT - 11 organs
    "organsmnist": 11,     # Abdominal CT - 11 organs
}

# ============================================
# Task types
# ============================================
# Task type for each dataset: "multi-class" or "multi-label"
TASK_TYPE = {
    # Non-MedMNIST datasets (all multi-class)
    "camelyon17wilds": "multi-class",
    "epistr": "binary-class",
    "peripheral_blood": "multi-class",
    "bone_marrow_smears_and_peripheral_blood": "multi-class",
    "fitzpatrick17k": "multi-class",
    "ddi": "binary-class",
    "retina": "ordinal",

    # MedMNIST 2D datasets
    "pathmnist": "multi-class",
    "chestmnist": "multi-label", 
    "dermamnist": "multi-class",
    "octmnist": "multi-class",
    "pneumoniamnist": "binary-class",
    "retinamnist": "ordinal",
    "breastmnist": "binary-class",
    "bloodmnist": "multi-class",
    "tissuemnist": "multi-class",
    "organamnist": "multi-class",
    "organcmnist": "multi-class",
    "organsmnist": "multi-class",
}

# ============================================
# Available dataset splits
# ============================================
DATASET_SPLITS = {
    # Camelyon17WILDS
    "camelyon17wilds": ["train", "val", "id_val", "test"],

    # Epithelium-Stroma
    "epistr": ["train", "val", "test"],

    # Peripheral Blood
    "peripheral_blood": ["train", "val", "test"],

    # bone marrow smears and peripheral blood smears
    "bone_marrow_smears_and_peripheral_blood": ["train", "val", "test"],

    # Fitzpatrick17k
    "fitzpatrick17k": ["train", "val", "test"],

    # DDI
    "ddi": ["train", "val", "test"],

    # Retina
    "retina": ["train", "val", "test"],

    # MedMNIST 2D datasets (standard train/val/test splits)
    "pathmnist": ["train", "val", "test"],
    "chestmnist": ["train", "val", "test"],
    "dermamnist": ["train", "val", "test"],
    "octmnist": ["train", "val", "test"],
    "pneumoniamnist": ["train", "val", "test"],
    "retinamnist": ["train", "val", "test"],
    "breastmnist": ["train", "val", "test"],
    "bloodmnist": ["train", "val", "test"],
    "tissuemnist": ["train", "val", "test"],
    "organamnist": ["train", "val", "test"],
    "organcmnist": ["train", "val", "test"],
    "organsmnist": ["train", "val", "test"],
}

# ============================================
# Detailed Dataset Statistics (Auto-generated)
# ============================================

CLASS_LABELS = {
    # camelyon17wilds
    "camelyon17wilds": {
        "0": "normal",
        "1": "tumor"
    },
    # epistr
    "epistr": {
        "0": "epithelium",
        "1": "stroma"
    },
    # peripheral_blood
    "peripheral_blood": {
        "0": "basophil",
        "1": "eosinophil",
        "2": "erythroblast",
        "3": "lymphocyte_atypical",
        "4": "lymphocyte_typical",
        "5": "metamyelocyte",
        "6": "monocyte",
        "7": "myelocyte",
        "8": "myeloblast",
        "9": "neutrophil_band",
        "10": "neutrophil_segmented",
        "11": "promyelocyte",
        "12": "smudge_cell"
    },
    # bone_marrow_smears_and_peripheral_blood
    "bone_marrow_smears_and_peripheral_blood": {
        "0": "basophil",
        "1": "blast",
        "2": "erythroblast",
        "3": "eosinophil",
        "4": "lymphocyte_atypical",
        "5": "lymphocyte_typical",
        "6": "metamyelocyte",
        "7": "monocyte",
        "8": "myelocyte",
        "9": "neutrophil_band",
        "10": "neutrophil_segmented",
        "11": "promyelocyte",
        "12": "smudge_cell"
    },
    # fitzpatrick17k
    "fitzpatrick17k": {
        "0": "non-neoplastic",
        "1": "benign",
        "2": "malignant"
    },
    # ddi
    "ddi": {
        "0": "benign",
        "1": "malignant"
    },
    # retina
    "retina": {
        "0": "no_DR",
        "1": "mild",
        "2": "moderate",
        "3": "severe",
        "4": "proliferative_DR"
    },
    # pathmnist
    "pathmnist": {
        "0": "adipose",
        "1": "background",
        "2": "debris",
        "3": "lymphocytes",
        "4": "mucus",
        "5": "smooth muscle",
        "6": "normal colon mucosa",
        "7": "cancer-associated stroma",
        "8": "colorectal adenocarcinoma epithelium"
    },
    # chestmnist
    "chestmnist": {
        "0": "atelectasis",
        "1": "cardiomegaly",
        "2": "effusion",
        "3": "infiltration",
        "4": "mass",
        "5": "nodule",
        "6": "pneumonia",
        "7": "pneumothorax",
        "8": "consolidation",
        "9": "edema",
        "10": "emphysema",
        "11": "fibrosis",
        "12": "pleural",
        "13": "hernia"
    },
    # dermamnist
    "dermamnist": {
        "0": "actinic keratoses and intraepithelial carcinoma",
        "1": "basal cell carcinoma",
        "2": "benign keratosis-like lesions",
        "3": "dermatofibroma",
        "4": "melanoma",
        "5": "melanocytic nevi",
        "6": "vascular lesions"
    },
    # octmnist
    "octmnist": {
        "0": "choroidal neovascularization",
        "1": "diabetic macular edema",
        "2": "drusen",
        "3": "normal"
    },
    # pneumoniamnist
    "pneumoniamnist": {
        "0": "normal",
        "1": "pneumonia"
    },
    # retinamnist
    "retinamnist": {
        "0": "0",
        "1": "1",
        "2": "2",
        "3": "3",
        "4": "4"
    },
    # breastmnist
    "breastmnist": {
        "0": "malignant",
        "1": "normal, benign"
    },
    # bloodmnist
    "bloodmnist": {
        "0": "basophil",
        "1": "eosinophil",
        "2": "erythroblast",
        "3": "immature granulocytes(myelocytes, metamyelocytes and promyelocytes)",
        "4": "lymphocyte",
        "5": "monocyte",
        "6": "neutrophil",
        "7": "platelet"
    },
    # tissuemnist
    "tissuemnist": {
        "0": "Collecting Duct, Connecting Tubule",
        "1": "Distal Convoluted Tubule",
        "2": "Glomerular endothelial cells",
        "3": "Interstitial endothelial cells",
        "4": "Leukocytes",
        "5": "Podocytes",
        "6": "Proximal Tubule Segments",
        "7": "Thick Ascending Limb"
    },
    # organamnist
    "organamnist": {
        "0": "bladder",
        "1": "femur-left",
        "2": "femur-right",
        "3": "heart",
        "4": "kidney-left",
        "5": "kidney-right",
        "6": "liver",
        "7": "lung-left",
        "8": "lung-right",
        "9": "pancreas",
        "10": "spleen"
    },
    # organcmnist
    "organcmnist": {
        "0": "bladder",
        "1": "femur-left",
        "2": "femur-right",
        "3": "heart",
        "4": "kidney-left",
        "5": "kidney-right",
        "6": "liver",
        "7": "lung-left",
        "8": "lung-right",
        "9": "pancreas",
        "10": "spleen"
    },
    # organsmnist
    "organsmnist": {
        "0": "bladder",
        "1": "femur-left",
        "2": "femur-right",
        "3": "heart",
        "4": "kidney-left",
        "5": "kidney-right",
        "6": "liver",
        "7": "lung-left",
        "8": "lung-right",
        "9": "pancreas",
        "10": "spleen"
    },
}

SAMPLES_PER_SPLIT = {
    # camelyon17wilds
    "camelyon17wilds": {
        "train": 302436,
        "val": 34904,
        "id_val": 33560,
        "test": 85054
    },
    # epistr
    "epistr": {
        "train": 8337,
        "val": 5920,
        "test": 1376
    },
    # peripheral_blood
    "peripheral_blood": {
        "train": 44930,
        "val": 11234,
        "test": 18339
    },
    # bone_marrow_smears_and_peripheral_blood
    "bone_marrow_smears_and_peripheral_blood": {
        "train": 147799,
        "val": 18365,
        "test": 41621
    },
    # fitzpatrick17k
    "fitzpatrick17k": {
        "train": 7755,
        "val": 6089,
        "test": 2168
    },
    # ddi
    "ddi": {
        "train": 208,
        "val": 241,
        "test": 207
    },
    # retina
    "retina": {
        "train": 4862,
        "val": 455,
        "test": 1744
    },
    # pathmnist
    "pathmnist": {
        "train": 89996,
        "val": 10004,
        "test": 7180
    },
    # chestmnist
    "chestmnist": {
        "train": 78468,
        "val": 11219,
        "test": 22433
    },
    # dermamnist
    "dermamnist": {
        "train": 7007,
        "val": 1003,
        "test": 2005
    },
    # octmnist
    "octmnist": {
        "train": 97477,
        "val": 10832,
        "test": 1000
    },
    # pneumoniamnist
    "pneumoniamnist": {
        "train": 4708,
        "val": 524,
        "test": 624
    },
    # retinamnist
    "retinamnist": {
        "train": 1080,
        "val": 120,
        "test": 400
    },
    # breastmnist
    "breastmnist": {
        "train": 546,
        "val": 78,
        "test": 156
    },
    # bloodmnist
    "bloodmnist": {
        "train": 11959,
        "val": 1712,
        "test": 3421
    },
    # tissuemnist
    "tissuemnist": {
        "train": 165466,
        "val": 23640,
        "test": 47280
    },
    # organamnist
    "organamnist": {
        "train": 34561,
        "val": 6491,
        "test": 17778
    },
    # organcmnist
    "organcmnist": {
        "train": 12975,
        "val": 2392,
        "test": 8216
    },
    # organsmnist
    "organsmnist": {
        "train": 13932,
        "val": 2452,
        "test": 8827
    },
}

INCIDENCE_RATES = {
    # camelyon17wilds
    "camelyon17wilds": {
        "train": {
            "0": 0.499431,
            "1": 0.500569
        },
        "val": {
            "0": 0.5,
            "1": 0.5
        },
        "id_val": {
            "0": 0.505125,
            "1": 0.494875
        },
        "test": {
            "0": 0.5,
            "1": 0.5
        }
    },
    # epistr
    "epistr": {
        "train": {
            "0": 0.413458,
            "1": 0.586542
        },
        "val": {
            "0": 0.516892,
            "1": 0.483108
        },
        "test": {
            "0": 0.599564,
            "1": 0.400436
        }
    },
    # peripheral_blood
    "peripheral_blood": {
        "train": {
            "0": 0.032651,
            "1": 0.099065,
            "2": 0.0645,
            "3": 0.124371,
            "4": 0.120098,
            "5": 0.026664,
            "6": 0.069976,
            "7": 0.033563,
            "8": 0.153238,
            "9": 0.041309,
            "10": 0.156978,
            "11": 0.060004,
            "12": 0.017583
        },
        "val": {
            "0": 0.032669,
            "1": 0.099163,
            "2": 0.064447,
            "3": 0.124355,
            "4": 0.120171,
            "5": 0.026705,
            "6": 0.069966,
            "7": 0.03347,
            "8": 0.153196,
            "9": 0.041303,
            "10": 0.156934,
            "11": 0.059996,
            "12": 0.017625
        },
        "test": {
            "0": 0.004308,
            "1": 0.02312,
            "2": 0.004253,
            "3": 0.0006,
            "4": 0.214679,
            "5": 0.000818,
            "6": 0.097552,
            "7": 0.00229,
            "8": 0.178199,
            "9": 0.005944,
            "10": 0.462621,
            "11": 0.004799,
            "12": 0.000818
        }
    },
    # bone_marrow_smears_and_peripheral_blood
    "bone_marrow_smears_and_peripheral_blood": {
        "train": {
            "0": 0.002984,
            "1": 0.081009,
            "2": 0.203892,
            "3": 0.039858,
            "4": 0.054385,
            "5": 0.177552,
            "6": 0.02067,
            "7": 0.027334,
            "8": 0.044358,
            "9": 0.067443,
            "10": 0.199081,
            "11": 0.081151,
            "12": 0.000284
        },
        "val": {
            "0": 0.004302,
            "1": 0.179363,
            "2": 0.004247,
            "3": 0.023087,
            "4": 0.000599,
            "5": 0.214375,
            "6": 0.000817,
            "7": 0.097414,
            "8": 0.002287,
            "9": 0.005935,
            "10": 0.461966,
            "11": 0.004792,
            "12": 0.000817
        },
        "test": {
            "0": 0.0148,
            "1": 0.206771,
            "2": 0.049759,
            "3": 0.058816,
            "4": 0.167824,
            "5": 0.132914,
            "6": 0.011605,
            "7": 0.060306,
            "8": 0.017948,
            "9": 0.016506,
            "10": 0.172269,
            "11": 0.066745,
            "12": 0.023738
        }
    },
    # fitzpatrick17k
    "fitzpatrick17k": {
        "train": {
            "0": 0.702128,
            "1": 0.143778,
            "2": 0.154094
        },
        "val": {
            "0": 0.737395,
            "1": 0.138282,
            "2": 0.124323
        },
        "test": {
            "0": 0.810424,
            "1": 0.093635,
            "2": 0.095941
        }
    },
    # ddi
    "ddi": {
        "train": {
            "0": 0.764423,
            "1": 0.235577
        },
        "val": {
            "0": 0.692946,
            "1": 0.307054
        },
        "test": {
            "0": 0.768116,
            "1": 0.231884
        }
    },
    # retina
    "retina": {
        "train": {
            "0": 0.44529,
            "1": 0.125463,
            "2": 0.254833,
            "3": 0.089058,
            "4": 0.085356
        },
        "val": {
            "0": 0.283516,
            "1": 0.048352,
            "2": 0.342857,
            "3": 0.184615,
            "4": 0.140659
        },
        "test": {
            "0": 0.583142,
            "1": 0.154817,
            "2": 0.198968,
            "3": 0.043005,
            "4": 0.020069
        }
    },
    # pathmnist
    "pathmnist": {
        "train": {
            "0": 0.104071,
            "1": 0.10566,
            "2": 0.115116,
            "3": 0.115572,
            "4": 0.08896,
            "5": 0.135362,
            "6": 0.087626,
            "7": 0.10446,
            "8": 0.143173
        },
        "val": {
            "0": 0.104058,
            "1": 0.105658,
            "2": 0.115154,
            "3": 0.115554,
            "4": 0.088964,
            "5": 0.135346,
            "6": 0.087665,
            "7": 0.104458,
            "8": 0.143143
        },
        "test": {
            "0": 0.186351,
            "1": 0.117967,
            "2": 0.047214,
            "3": 0.088301,
            "4": 0.14415,
            "5": 0.082451,
            "6": 0.103203,
            "7": 0.058635,
            "8": 0.171727
        }
    },
    # chestmnist
    "chestmnist": {
        "train": {
            "0": 0.101901,
            "1": 0.024851,
            "2": 0.118023,
            "3": 0.177321,
            "4": 0.050823,
            "5": 0.055755,
            "6": 0.012464,
            "7": 0.047217,
            "8": 0.041584,
            "9": 0.021537,
            "10": 0.022927,
            "11": 0.014758,
            "12": 0.029044,
            "13": 0.001835
        },
        "val": {
            "0": 0.099742,
            "1": 0.021392,
            "2": 0.115162,
            "3": 0.179873,
            "4": 0.055709,
            "5": 0.054639,
            "6": 0.011855,
            "7": 0.044924,
            "8": 0.039843,
            "9": 0.017827,
            "10": 0.01854,
            "11": 0.014796,
            "12": 0.033158,
            "13": 0.003655
        },
        "test": {
            "0": 0.107877,
            "1": 0.025944,
            "2": 0.122766,
            "3": 0.175545,
            "4": 0.050506,
            "5": 0.059511,
            "6": 0.010788,
            "7": 0.048545,
            "8": 0.04266,
            "9": 0.01841,
            "10": 0.02269,
            "11": 0.016137,
            "12": 0.03272,
            "13": 0.001872
        }
    },
    # dermamnist
    "dermamnist": {
        "train": {
            "0": 0.032539,
            "1": 0.051234,
            "2": 0.109747,
            "3": 0.011417,
            "4": 0.111175,
            "5": 0.669759,
            "6": 0.014129
        },
        "val": {
            "0": 0.032901,
            "1": 0.051844,
            "2": 0.109671,
            "3": 0.011964,
            "4": 0.110668,
            "5": 0.668993,
            "6": 0.013958
        },
        "test": {
            "0": 0.032918,
            "1": 0.051372,
            "2": 0.109726,
            "3": 0.011471,
            "4": 0.111222,
            "5": 0.668828,
            "6": 0.014464
        }
    },
    # octmnist
    "octmnist": {
        "train": {
            "0": 0.343507,
            "1": 0.104773,
            "2": 0.079547,
            "3": 0.472173
        },
        "val": {
            "0": 0.343519,
            "1": 0.104782,
            "2": 0.079579,
            "3": 0.47212
        },
        "test": {
            "0": 0.25,
            "1": 0.25,
            "2": 0.25,
            "3": 0.25
        }
    },
    # pneumoniamnist
    "pneumoniamnist": {
        "train": {
            "0": 0.257859,
            "1": 0.742141
        },
        "val": {
            "0": 0.257634,
            "1": 0.742366
        },
        "test": {
            "0": 0.375,
            "1": 0.625
        }
    },
    # retinamnist
    "retinamnist": {
        "train": {
            "0": 0.45,
            "1": 0.118519,
            "2": 0.190741,
            "3": 0.17963,
            "4": 0.061111
        },
        "val": {
            "0": 0.45,
            "1": 0.1,
            "2": 0.233333,
            "3": 0.166667,
            "4": 0.05
        },
        "test": {
            "0": 0.435,
            "1": 0.115,
            "2": 0.23,
            "3": 0.17,
            "4": 0.05
        }
    },
    # breastmnist
    "breastmnist": {
        "train": {
            "0": 0.269231,
            "1": 0.730769
        },
        "val": {
            "0": 0.269231,
            "1": 0.730769
        },
        "test": {
            "0": 0.269231,
            "1": 0.730769
        }
    },
    # bloodmnist
    "bloodmnist": {
        "train": {
            "0": 0.071243,
            "1": 0.182373,
            "2": 0.090727,
            "3": 0.169412,
            "4": 0.070993,
            "5": 0.083034,
            "6": 0.194832,
            "7": 0.137386
        },
        "val": {
            "0": 0.071262,
            "1": 0.182243,
            "2": 0.090537,
            "3": 0.169393,
            "4": 0.071262,
            "5": 0.083528,
            "6": 0.194509,
            "7": 0.137266
        },
        "test": {
            "0": 0.071324,
            "1": 0.182403,
            "2": 0.090909,
            "3": 0.169249,
            "4": 0.071032,
            "5": 0.083017,
            "6": 0.19468,
            "7": 0.137387
        }
    },
    # tissuemnist
    "tissuemnist": {
        "train": {
            "0": 0.320761,
            "1": 0.047224,
            "2": 0.035451,
            "3": 0.093107,
            "4": 0.071247,
            "5": 0.046565,
            "6": 0.236925,
            "7": 0.148719
        },
        "val": {
            "0": 0.320728,
            "1": 0.04725,
            "2": 0.035448,
            "3": 0.093105,
            "4": 0.071235,
            "5": 0.046574,
            "6": 0.236929,
            "7": 0.148731
        },
        "test": {
            "0": 0.320749,
            "1": 0.047229,
            "2": 0.03547,
            "3": 0.093105,
            "4": 0.071256,
            "5": 0.046574,
            "6": 0.236908,
            "7": 0.14871
        }
    },
    # organamnist
    "organamnist": {
        "train": {
            "0": 0.056596,
            "1": 0.040219,
            "2": 0.039264,
            "3": 0.042649,
            "4": 0.114667,
            "5": 0.110442,
            "6": 0.178351,
            "7": 0.113394,
            "8": 0.113683,
            "9": 0.0877,
            "10": 0.103035
        },
        "val": {
            "0": 0.049453,
            "1": 0.035896,
            "2": 0.034663,
            "3": 0.060391,
            "4": 0.087506,
            "5": 0.098136,
            "6": 0.159143,
            "7": 0.159143,
            "8": 0.155446,
            "9": 0.081497,
            "10": 0.078724
        },
        "test": {
            "0": 0.058274,
            "1": 0.044099,
            "2": 0.044606,
            "3": 0.044156,
            "4": 0.116099,
            "5": 0.11053,
            "6": 0.184779,
            "7": 0.098268,
            "8": 0.10198,
            "9": 0.091236,
            "10": 0.105974
        }
    },
    # organcmnist
    "organcmnist": {
        "train": {
            "0": 0.088478,
            "1": 0.047707,
            "2": 0.045857,
            "3": 0.046243,
            "4": 0.083854,
            "5": 0.090173,
            "6": 0.230135,
            "7": 0.077225,
            "8": 0.078767,
            "9": 0.090405,
            "10": 0.121156
        },
        "val": {
            "0": 0.079849,
            "1": 0.042642,
            "2": 0.040134,
            "3": 0.084448,
            "4": 0.055184,
            "5": 0.065635,
            "6": 0.179348,
            "7": 0.145067,
            "8": 0.147157,
            "9": 0.074833,
            "10": 0.085702
        },
        "test": {
            "0": 0.100779,
            "1": 0.052459,
            "2": 0.051241,
            "3": 0.051241,
            "4": 0.088486,
            "5": 0.08946,
            "6": 0.223345,
            "7": 0.066821,
            "8": 0.067795,
            "9": 0.091285,
            "10": 0.117089
        }
    },
    # organsmnist
    "organsmnist": {
        "train": {
            "0": 0.0824,
            "1": 0.04522,
            "2": 0.044071,
            "3": 0.051751,
            "4": 0.081252,
            "5": 0.080319,
            "6": 0.248636,
            "7": 0.053187,
            "8": 0.057637,
            "9": 0.143842,
            "10": 0.111685
        },
        "val": {
            "0": 0.076672,
            "1": 0.042414,
            "2": 0.038744,
            "3": 0.100326,
            "4": 0.057096,
            "5": 0.064845,
            "6": 0.200245,
            "7": 0.106444,
            "8": 0.112153,
            "9": 0.114192,
            "10": 0.086868
        },
        "test": {
            "0": 0.091877,
            "1": 0.049734,
            "2": 0.050414,
            "3": 0.057777,
            "4": 0.079755,
            "5": 0.078509,
            "6": 0.235414,
            "7": 0.044976,
            "8": 0.049734,
            "9": 0.152147,
            "10": 0.109664
        }
    },
}

IMBALANCE_RATIO = {
    # camelyon17wilds
    "camelyon17wilds": {
        "train": 1.0023,
        "val": 1.0,
        "id_val": 1.0207,
        "test": 1.0
    },
    # epistr
    "epistr": {
        "train": 1.4186,
        "val": 1.0699,
        "test": 1.4973
    },
    # peripheral_blood
    "peripheral_blood": {
        "train": 8.9278,
        "val": 8.904,
        "test": 771.2727
    },
    # bone_marrow_smears_and_peripheral_blood
    "bone_marrow_smears_and_peripheral_blood": {
        "train": 717.5,
        "val": 771.2727,
        "test": 17.8178
    },
    # fitzpatrick17k
    "fitzpatrick17k": {
        "train": 4.8834,
        "val": 5.9313,
        "test": 8.6552
    },
    # ddi
    "ddi": {
        "train": 3.2449,
        "val": 2.2568,
        "test": 3.3125
    },
    # retina
    "retina": {
        "train": 5.2169,
        "val": 7.0909,
        "test": 29.0571
    },
    # pathmnist
    "pathmnist": {
        "train": 1.6339,
        "val": 1.6328,
        "test": 3.9469
    },
    # chestmnist
    "chestmnist": {
        "train": 96.625,
        "val": 49.2195,
        "test": 93.7619
    },
    # dermamnist
    "dermamnist": {
        "train": 58.6625,
        "val": 55.9167,
        "test": 58.3043
    },
    # octmnist
    "octmnist": {
        "train": 5.9358,
        "val": 5.9327,
        "test": 1.0
    },
    # pneumoniamnist
    "pneumoniamnist": {
        "train": 2.8781,
        "val": 2.8815,
        "test": 1.6667
    },
    # retinamnist
    "retinamnist": {
        "train": 7.3636,
        "val": 9.0,
        "test": 8.7
    },
    # breastmnist
    "breastmnist": {
        "train": 2.7143,
        "val": 2.7143,
        "test": 2.7143
    },
    # bloodmnist
    "bloodmnist": {
        "train": 2.7444,
        "val": 2.7295,
        "test": 2.7407
    },
    # tissuemnist
    "tissuemnist": {
        "train": 9.0479,
        "val": 9.0477,
        "test": 9.0429
    },
    # organamnist
    "organamnist": {
        "train": 4.5424,
        "val": 4.5911,
        "test": 4.1901
    },
    # organcmnist
    "organcmnist": {
        "train": 5.0185,
        "val": 4.4688,
        "test": 4.3587
    },
    # organsmnist
    "organsmnist": {
        "train": 5.6417,
        "val": 5.1684,
        "test": 5.2343
    },
}

NORMALIZED_SHANNON_ENTROPY = {
    # camelyon17wilds
    "camelyon17wilds": {
        "train": 1.0,
        "val": 1.0,
        "id_val": 0.9999,
        "test": 1.0
    },
    # epistr
    "epistr": {
        "train": 0.9783,
        "val": 0.9992,
        "test": 0.9712
    },
    # peripheral_blood
    "peripheral_blood": {
        "train": 0.927,
        "val": 0.927,
        "test": 0.5619
    },
    # bone_marrow_smears_and_peripheral_blood
    "bone_marrow_smears_and_peripheral_blood": {
        "train": 0.844,
        "val": 0.562,
        "test": 0.8598
    },
    # fitzpatrick17k
    "fitzpatrick17k": {
        "train": 0.7422,
        "val": 0.6894,
        "test": 0.5616
    },
    # ddi
    "ddi": {
        "train": 0.7876,
        "val": 0.8897,
        "test": 0.7813
    },
    # retina
    "retina": {
        "train": 0.8665,
        "val": 0.9063,
        "test": 0.7073
    },
    # pathmnist
    "pathmnist": {
        "train": 0.9943,
        "val": 0.9943,
        "test": 0.9612
    },
    # chestmnist
    "chestmnist": {
        "train": 0.861,
        "val": 0.8573,
        "test": 0.8603
    },
    # dermamnist
    "dermamnist": {
        "train": 0.5808,
        "val": 0.5824,
        "test": 0.5823
    },
    # octmnist
    "octmnist": {
        "train": 0.8361,
        "val": 0.8362,
        "test": 1.0
    },
    # pneumoniamnist
    "pneumoniamnist": {
        "train": 0.8235,
        "val": 0.8232,
        "test": 0.9544
    },
    # retinamnist
    "retinamnist": {
        "train": 0.8744,
        "val": 0.8559,
        "test": 0.8698
    },
    # breastmnist
    "breastmnist": {
        "train": 0.8404,
        "val": 0.8404,
        "test": 0.8404
    },
    # bloodmnist
    "bloodmnist": {
        "train": 0.9632,
        "val": 0.9634,
        "test": 0.9633
    },
    # tissuemnist
    "tissuemnist": {
        "train": 0.8675,
        "val": 0.8675,
        "test": 0.8675
    },
    # organamnist
    "organamnist": {
        "train": 0.9568,
        "val": 0.9483,
        "test": 0.9602
    },
    # organcmnist
    "organcmnist": {
        "train": 0.9496,
        "val": 0.954,
        "test": 0.9544
    },
    # organsmnist
    "organsmnist": {
        "train": 0.9314,
        "val": 0.9568,
        "test": 0.9356
    },
}

NORMALIZATION_MEAN_PER_SPLIT = {
    # camelyon17wilds
    "camelyon17wilds": {
        "train": [
            0.744,
            0.5895,
            0.7213
        ],
        "val": [
            0.6096,
            0.4611,
            0.5927
        ],
        "id_val": [
            0.7443,
            0.59,
            0.7216
        ],
        "test": [
            0.6728,
            0.4831,
            0.7393
        ]
    },
    # epistr
    "epistr": {
        "train": [
            0.736,
            0.5158,
            0.8072
        ],
        "val": [
            0.7903,
            0.5115,
            0.8753
        ],
        "test": [
            0.6364,
            0.6185,
            0.6721
        ]
    },
    # peripheral_blood
    "peripheral_blood": {
        "train": [
            0.7874,
            0.6866,
            0.7588
        ],
        "val": [
            0.7876,
            0.6866,
            0.7587
        ],
        "test": [
            0.8209,
            0.7283,
            0.8364
        ]
    },
    # bone_marrow_smears_and_peripheral_blood
    "bone_marrow_smears_and_peripheral_blood": {
        "train": [
            0.5531,
            0.4894,
            0.7275
        ],
        "val": [
            0.8209,
            0.7282,
            0.8364
        ],
        "test": [
            0.743,
            0.6563,
            0.7812
        ]
    },
    # fitzpatrick17k
    "fitzpatrick17k": {
        "train": [
            0.6219,
            0.4917,
            0.4478
        ],
        "val": [
            0.6085,
            0.4565,
            0.3773
        ],
        "test": [
            0.5333,
            0.4131,
            0.3619
        ]
    },
    # ddi
    "ddi": {
        "train": [
            0.6365,
            0.5235,
            0.4556
        ],
        "val": [
            0.6097,
            0.4905,
            0.4009
        ],
        "test": [
            0.5392,
            0.439,
            0.3576
        ]
    },
    # retina
    "retina": {
        "train": [
            0.3953,
            0.2224,
            0.0987
        ],
        "val": [
            0.4396,
            0.2131,
            0.0685
        ],
        "test": [
            0.2739,
            0.1268,
            0.0452
        ]
    },
    # pathmnist
    "pathmnist": {
        "train": [
            0.7405,
            0.533,
            0.7058
        ],
        "val": [
            0.7414,
            0.5345,
            0.7069
        ],
        "test": [
            0.7268,
            0.5353,
            0.7092
        ]
    },
    # chestmnist
    "chestmnist": {
        "train": [
            0.4979,
            0.4979,
            0.4979
        ],
        "val": [
            0.5,
            0.5,
            0.5
        ],
        "test": [
            0.4977,
            0.4977,
            0.4977
        ]
    },
    # dermamnist
    "dermamnist": {
        "train": [
            0.7632,
            0.5381,
            0.5615
        ],
        "val": [
            0.7659,
            0.5421,
            0.5664
        ],
        "test": [
            0.7648,
            0.537,
            0.5594
        ]
    },
    # octmnist
    "octmnist": {
        "train": [
            0.1896,
            0.1896,
            0.1896
        ],
        "val": [
            0.1891,
            0.1891,
            0.1891
        ],
        "test": [
            0.2039,
            0.2039,
            0.2039
        ]
    },
    # pneumoniamnist
    "pneumoniamnist": {
        "train": [
            0.5717,
            0.5717,
            0.5717
        ],
        "val": [
            0.5689,
            0.5689,
            0.5689
        ],
        "test": [
            0.5637,
            0.5637,
            0.5637
        ]
    },
    # retinamnist
    "retinamnist": {
        "train": [
            0.3945,
            0.2416,
            0.1453
        ],
        "val": [
            0.3851,
            0.2405,
            0.1418
        ],
        "test": [
            0.382,
            0.2322,
            0.1373
        ]
    },
    # breastmnist
    "breastmnist": {
        "train": [
            0.3277,
            0.3277,
            0.3277
        ],
        "val": [
            0.3389,
            0.3389,
            0.3389
        ],
        "test": [
            0.3361,
            0.3361,
            0.3361
        ]
    },
    # bloodmnist
    "bloodmnist": {
        "train": [
            0.7961,
            0.6596,
            0.6964
        ],
        "val": [
            0.7961,
            0.6599,
            0.6966
        ],
        "test": [
            0.7958,
            0.6593,
            0.6962
        ]
    },
    # tissuemnist
    "tissuemnist": {
        "train": [
            0.1021,
            0.1021,
            0.1021
        ],
        "val": [
            0.1021,
            0.1021,
            0.1021
        ],
        "test": [
            0.1023,
            0.1023,
            0.1023
        ]
    },
    # organamnist
    "organamnist": {
        "train": [
            0.468,
            0.468,
            0.468
        ],
        "val": [
            0.4699,
            0.4699,
            0.4699
        ],
        "test": [
            0.4601,
            0.4601,
            0.4601
        ]
    },
    # organcmnist
    "organcmnist": {
        "train": [
            0.4942,
            0.4942,
            0.4942
        ],
        "val": [
            0.4978,
            0.4978,
            0.4978
        ],
        "test": [
            0.4796,
            0.4796,
            0.4796
        ]
    },
    # organsmnist
    "organsmnist": {
        "train": [
            0.4952,
            0.4952,
            0.4952
        ],
        "val": [
            0.4983,
            0.4983,
            0.4983
        ],
        "test": [
            0.4799,
            0.4799,
            0.4799
        ]
    },
}

NORMALIZATION_STD_PER_SPLIT = {
    # camelyon17wilds
    "camelyon17wilds": {
        "train": [
            0.1787,
            0.2131,
            0.1721
        ],
        "val": [
            0.1863,
            0.2187,
            0.1735
        ],
        "id_val": [
            0.1797,
            0.2142,
            0.1731
        ],
        "test": [
            0.2075,
            0.2352,
            0.133
        ]
    },
    # epistr
    "epistr": {
        "train": [
            0.1948,
            0.2434,
            0.1438
        ],
        "val": [
            0.1822,
            0.2273,
            0.1153
        ],
        "test": [
            0.1598,
            0.1745,
            0.207
        ]
    },
    # peripheral_blood
    "peripheral_blood": {
        "train": [
            0.1994,
            0.2461,
            0.1533
        ],
        "val": [
            0.1999,
            0.2464,
            0.1535
        ],
        "test": [
            0.1712,
            0.2586,
            0.1029
        ]
    },
    # bone_marrow_smears_and_peripheral_blood
    "bone_marrow_smears_and_peripheral_blood": {
        "train": [
            0.2427,
            0.283,
            0.1777
        ],
        "val": [
            0.1712,
            0.2587,
            0.1029
        ],
        "test": [
            0.2027,
            0.2662,
            0.1772
        ]
    },
    # fitzpatrick17k
    "fitzpatrick17k": {
        "train": [
            0.2279,
            0.1982,
            0.1991
        ],
        "val": [
            0.2199,
            0.1908,
            0.1951
        ],
        "test": [
            0.2288,
            0.2205,
            0.2349
        ]
    },
    # ddi
    "ddi": {
        "train": [
            0.1831,
            0.1881,
            0.1985
        ],
        "val": [
            0.2087,
            0.2096,
            0.2173
        ],
        "test": [
            0.2188,
            0.2213,
            0.2273
        ]
    },
    # retina
    "retina": {
        "train": [
            0.2806,
            0.1649,
            0.1091
        ],
        "val": [
            0.3097,
            0.1652,
            0.0841
        ],
        "test": [
            0.3133,
            0.1482,
            0.059
        ]
    },
    # pathmnist
    "pathmnist": {
        "train": [
            0.1651,
            0.2174,
            0.1574
        ],
        "val": [
            0.1647,
            0.2178,
            0.1574
        ],
        "test": [
            0.1821,
            0.2426,
            0.1773
        ]
    },
    # chestmnist
    "chestmnist": {
        "train": [
            0.248,
            0.248,
            0.248
        ],
        "val": [
            0.2502,
            0.2502,
            0.2502
        ],
        "test": [
            0.2473,
            0.2473,
            0.2473
        ]
    },
    # dermamnist
    "dermamnist": {
        "train": [
            0.1368,
            0.1587,
            0.1769
        ],
        "val": [
            0.1344,
            0.1558,
            0.1739
        ],
        "test": [
            0.1407,
            0.1589,
            0.1772
        ]
    },
    # octmnist
    "octmnist": {
        "train": [
            0.2148,
            0.2148,
            0.2148
        ],
        "val": [
            0.2142,
            0.2142,
            0.2142
        ],
        "test": [
            0.2327,
            0.2327,
            0.2327
        ]
    },
    # pneumoniamnist
    "pneumoniamnist": {
        "train": [
            0.177,
            0.177,
            0.177
        ],
        "val": [
            0.1776,
            0.1776,
            0.1776
        ],
        "test": [
            0.1784,
            0.1784,
            0.1784
        ]
    },
    # retinamnist
    "retinamnist": {
        "train": [
            0.3238,
            0.2106,
            0.1513
        ],
        "val": [
            0.316,
            0.2066,
            0.1488
        ],
        "test": [
            0.3147,
            0.2032,
            0.1425
        ]
    },
    # breastmnist
    "breastmnist": {
        "train": [
            0.2194,
            0.2194,
            0.2194
        ],
        "val": [
            0.2226,
            0.2226,
            0.2226
        ],
        "test": [
            0.2177,
            0.2177,
            0.2177
        ]
    },
    # bloodmnist
    "bloodmnist": {
        "train": [
            0.2265,
            0.2598,
            0.0962
        ],
        "val": [
            0.2253,
            0.2588,
            0.0959
        ],
        "test": [
            0.2267,
            0.2601,
            0.0965
        ]
    },
    # tissuemnist
    "tissuemnist": {
        "train": [
            0.0989,
            0.0989,
            0.0989
        ],
        "val": [
            0.0988,
            0.0988,
            0.0988
        ],
        "test": [
            0.0992,
            0.0992,
            0.0992
        ]
    },
    # organamnist
    "organamnist": {
        "train": [
            0.2876,
            0.2876,
            0.2876
        ],
        "val": [
            0.2896,
            0.2896,
            0.2896
        ],
        "test": [
            0.2732,
            0.2732,
            0.2732
        ]
    },
    # organcmnist
    "organcmnist": {
        "train": [
            0.2776,
            0.2776,
            0.2776
        ],
        "val": [
            0.2841,
            0.2841,
            0.2841
        ],
        "test": [
            0.264,
            0.264,
            0.264
        ]
    },
    # organsmnist
    "organsmnist": {
        "train": [
            0.2769,
            0.2769,
            0.2769
        ],
        "val": [
            0.2821,
            0.2821,
            0.2821
        ],
        "test": [
            0.2665,
            0.2665,
            0.2665
        ]
    },
}

IMAGE_DIMENSIONS = {
    # camelyon17wilds
    "camelyon17wilds": {
        "train": {
            "height": {
                "min": 96,
                "max": 96,
                "avg": 96.0
            },
            "width": {
                "min": 96,
                "max": 96,
                "avg": 96.0
            }
        },
        "val": {
            "height": {
                "min": 96,
                "max": 96,
                "avg": 96.0
            },
            "width": {
                "min": 96,
                "max": 96,
                "avg": 96.0
            }
        },
        "id_val": {
            "height": {
                "min": 96,
                "max": 96,
                "avg": 96.0
            },
            "width": {
                "min": 96,
                "max": 96,
                "avg": 96.0
            }
        },
        "test": {
            "height": {
                "min": 96,
                "max": 96,
                "avg": 96.0
            },
            "width": {
                "min": 96,
                "max": 96,
                "avg": 96.0
            }
        }
    },
    # epistr
    "epistr": {
        "train": {
            "height": {
                "min": 227,
                "max": 227,
                "avg": 227.0
            },
            "width": {
                "min": 227,
                "max": 227,
                "avg": 227.0
            }
        },
        "val": {
            "height": {
                "min": 227,
                "max": 227,
                "avg": 227.0
            },
            "width": {
                "min": 227,
                "max": 227,
                "avg": 227.0
            }
        },
        "test": {
            "height": {
                "min": 161,
                "max": 2373,
                "avg": 526.92
            },
            "width": {
                "min": 162,
                "max": 2372,
                "avg": 526.92
            }
        }
    },
    # peripheral_blood
    "peripheral_blood": {
        "train": {
            "height": {
                "min": 288,
                "max": 369,
                "avg": 307.44
            },
            "width": {
                "min": 288,
                "max": 366,
                "avg": 306.67
            }
        },
        "val": {
            "height": {
                "min": 288,
                "max": 369,
                "avg": 307.44
            },
            "width": {
                "min": 288,
                "max": 366,
                "avg": 306.66
            }
        },
        "test": {
            "height": {
                "min": 400,
                "max": 400,
                "avg": 400.0
            },
            "width": {
                "min": 400,
                "max": 400,
                "avg": 400.0
            }
        }
    },
    # bone_marrow_smears_and_peripheral_blood
    "bone_marrow_smears_and_peripheral_blood": {
        "train": {
            "height": {
                "min": 250,
                "max": 250,
                "avg": 250.0
            },
            "width": {
                "min": 250,
                "max": 250,
                "avg": 250.0
            }
        },
        "val": {
            "height": {
                "min": 400,
                "max": 400,
                "avg": 400.0
            },
            "width": {
                "min": 400,
                "max": 400,
                "avg": 400.0
            }
        },
        "test": {
            "height": {
                "min": 288,
                "max": 288,
                "avg": 288.0
            },
            "width": {
                "min": 288,
                "max": 288,
                "avg": 288.0
            }
        }
    },
    # fitzpatrick17k
    "fitzpatrick17k": {
        "train": {
            "height": {
                "min": 68,
                "max": 3240,
                "avg": 466.12
            },
            "width": {
                "min": 87,
                "max": 3872,
                "avg": 532.26
            }
        },
        "val": {
            "height": {
                "min": 66,
                "max": 3288,
                "avg": 442.72
            },
            "width": {
                "min": 91,
                "max": 3872,
                "avg": 520.27
            }
        },
        "test": {
            "height": {
                "min": 84,
                "max": 2289,
                "avg": 451.44
            },
            "width": {
                "min": 101,
                "max": 3080,
                "avg": 533.31
            }
        }
    },
    # ddi
    "ddi": {
        "train": {
            "height": {
                "min": 155,
                "max": 1258,
                "avg": 662.99
            },
            "width": {
                "min": 230,
                "max": 1634,
                "avg": 652.75
            }
        },
        "val": {
            "height": {
                "min": 229,
                "max": 1429,
                "avg": 904.78
            },
            "width": {
                "min": 207,
                "max": 1914,
                "avg": 810.01
            }
        },
        "test": {
            "height": {
                "min": 79,
                "max": 708,
                "avg": 501.66
            },
            "width": {
                "min": 155,
                "max": 953,
                "avg": 459.76
            }
        }
    },
    # retina
    "retina": {
        "train": {
            "height": {
                "min": 358,
                "max": 2848,
                "avg": 1613.51
            },
            "width": {
                "min": 474,
                "max": 4288,
                "avg": 1968.92
            }
        },
        "val": {
            "height": {
                "min": 2848,
                "max": 2848,
                "avg": 2848.0
            },
            "width": {
                "min": 4288,
                "max": 4288,
                "avg": 4288.0
            }
        },
        "test": {
            "height": {
                "min": 960,
                "max": 1536,
                "avg": 1345.05
            },
            "width": {
                "min": 1440,
                "max": 2304,
                "avg": 2020.39
            }
        }
    },
    # pathmnist
    "pathmnist": {
        "train": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        },
        "val": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        },
        "test": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        }
    },
    # chestmnist
    "chestmnist": {
        "train": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        },
        "val": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        },
        "test": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        }
    },
    # dermamnist
    "dermamnist": {
        "train": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        },
        "val": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        },
        "test": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        }
    },
    # octmnist
    "octmnist": {
        "train": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        },
        "val": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        },
        "test": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        }
    },
    # pneumoniamnist
    "pneumoniamnist": {
        "train": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        },
        "val": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        },
        "test": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        }
    },
    # retinamnist
    "retinamnist": {
        "train": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        },
        "val": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        },
        "test": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        }
    },
    # breastmnist
    "breastmnist": {
        "train": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        },
        "val": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        },
        "test": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        }
    },
    # bloodmnist
    "bloodmnist": {
        "train": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        },
        "val": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        },
        "test": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        }
    },
    # tissuemnist
    "tissuemnist": {
        "train": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        },
        "val": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        },
        "test": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        }
    },
    # organamnist
    "organamnist": {
        "train": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        },
        "val": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        },
        "test": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        }
    },
    # organcmnist
    "organcmnist": {
        "train": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        },
        "val": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        },
        "test": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        }
    },
    # organsmnist
    "organsmnist": {
        "train": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        },
        "val": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        },
        "test": {
            "height": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            },
            "width": {
                "min": 224,
                "max": 224,
                "avg": 224.0
            }
        }
    },
}

DATASET_METADATA = {
    # camelyon17wilds
    "camelyon17wilds": {
        "modality": "H\\&E Histopathology",
        "color_space": "RGB",
        "bit_depth": "8-bit"
    },
    # epistr
    "epistr": {
        "modality": "H\\&E Histopathology",
        "color_space": "RGB",
        "bit_depth": "8-bit"
    },
    # peripheral_blood
    "peripheral_blood": {
        "modality": "Blood Cell Microscopy",
        "color_space": "RGB",
        "bit_depth": "8-bit"
    },
    # bone_marrow_smears_and_peripheral_blood
    "bone_marrow_smears_and_peripheral_blood": {
        "modality": "Bone Marrow Cytology",
        "color_space": "RGB",
        "bit_depth": "8-bit"
    },
    # fitzpatrick17k
    "fitzpatrick17k": {
        "modality": "Dermatoscopy",
        "color_space": "RGB",
        "bit_depth": "8-bit"
    },
    # ddi
    "ddi": {
        "modality": "Dermatoscopy",
        "color_space": "RGB",
        "bit_depth": "8-bit"
    },
    # retina
    "retina": {
        "modality": "Fundus Photography",
        "color_space": "RGB",
        "bit_depth": "8-bit"
    },
    # pathmnist
    "pathmnist": {
        "modality": "Colon Pathology",
        "color_space": "RGB",
        "bit_depth": "8-bit"
    },
    # chestmnist
    "chestmnist": {
        "modality": "Chest X-Ray",
        "color_space": "Grayscale",
        "bit_depth": "8-bit"
    },
    # dermamnist
    "dermamnist": {
        "modality": "Dermatoscopy",
        "color_space": "RGB",
        "bit_depth": "8-bit"
    },
    # octmnist
    "octmnist": {
        "modality": "Retinal OCT",
        "color_space": "Grayscale",
        "bit_depth": "8-bit"
    },
    # pneumoniamnist
    "pneumoniamnist": {
        "modality": "Chest X-Ray",
        "color_space": "Grayscale",
        "bit_depth": "8-bit"
    },
    # retinamnist
    "retinamnist": {
        "modality": "Fundus Photography",
        "color_space": "RGB",
        "bit_depth": "8-bit"
    },
    # breastmnist
    "breastmnist": {
        "modality": "Breast Ultrasound",
        "color_space": "Grayscale",
        "bit_depth": "8-bit"
    },
    # bloodmnist
    "bloodmnist": {
        "modality": "Blood Cell Microscopy",
        "color_space": "RGB",
        "bit_depth": "8-bit"
    },
    # tissuemnist
    "tissuemnist": {
        "modality": "Kidney Cortex Microscopy",
        "color_space": "Grayscale",
        "bit_depth": "8-bit"
    },
    # organamnist
    "organamnist": {
        "modality": "Abdominal CT",
        "color_space": "Grayscale",
        "bit_depth": "8-bit"
    },
    # organcmnist
    "organcmnist": {
        "modality": "Abdominal CT",
        "color_space": "Grayscale",
        "bit_depth": "8-bit"
    },
    # organsmnist
    "organsmnist": {
        "modality": "Abdominal CT",
        "color_space": "Grayscale",
        "bit_depth": "8-bit"
    },
}
