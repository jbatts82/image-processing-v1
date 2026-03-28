"""Global configuration and defaults."""

# YOLO
YOLO_MODEL_DEFAULT = "yolov8n.pt"
YOLO_CONF_DEFAULT = 0.25

# Face detector (OpenCV Haar cascade)
FACE_SCALE_FACTOR = 1.1
FACE_MIN_NEIGHBORS = 5
FACE_MIN_SIZE = (30, 30)

# Scene classifier (HF ViT) — only used when --scene flag is passed
SCENE_CLASSIFIER_MODEL = "google/vit-base-patch16-224"
SCENE_CLASSIFIER_TOP_N = 5

# BLIP captioner — only used when --scene flag is passed
CAPTION_MODEL = "Salesforce/blip-image-captioning-base"

# Face embedding + clustering (FaceNet / DBSCAN)
EMBEDDING_MODEL = "vggface2"       # InceptionResnetV1 pretrained weights
EMBEDDING_IMG_SIZE = 160
EMBEDDING_MIN_FACE_PX = 40         # skip face crops smaller than this (blurry)
CLUSTER_EPS = 0.6                  # DBSCAN cosine distance threshold
CLUSTER_MIN_SAMPLES = 1            # every face is a core point; no noise cluster

# Supported image extensions
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}

# Output
OUTPUT_DIR_DEFAULT = "./output"
ANNOTATED_SUBDIR = "annotated"
HTML_REPORT_NAME = "report.html"
