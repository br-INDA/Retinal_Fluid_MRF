
import os
import joblib
import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt

from scipy import ndimage
from sklearn.mixture import GaussianMixture


# ==========================================
# CONFIGURATION
# ==========================================

RANDOM_STATE = 42

N_COMPONENTS = 4

TRAIN_SUBJECTS = 5

FLUID_SAMPLES_PER_SCAN = 1000
NONFLUID_SAMPLES_PER_SCAN = 3000

os.makedirs("models", exist_ok=True)
os.makedirs("results/images", exist_ok=True)


# ==========================================
# 1. LOAD DATASET
# ==========================================

print("Loading OCT dataset...")

data = sio.loadmat("dataset/UMN_Dataset.mat")

subjects = data["AllSubjects"]
masks = data["ManualFluid1"]

rng = np.random.default_rng(RANDOM_STATE)


# ==========================================
# 2. AUTOMATIC RETINAL TISSUE DETECTION
# ==========================================

def normalize_image(image):

    image = image.astype(np.float32)

    p1, p99 = np.percentile(image, [1, 99])

    image = np.clip(
        (image - p1) / (p99 - p1 + 1e-8),
        0,
        1
    )

    return image


def detect_retinal_tissue(image):

    """
    Detect retinal tissue using image information only.

    No expert annotation is used to define this mask.
    """

    # Smooth image
    smoothed = ndimage.gaussian_filter(
        image,
        sigma=1.5
    )

    # Initial tissue threshold
    binary_mask = smoothed > 0.18

    # Connect nearby tissue regions
    structure = np.ones((5, 15), dtype=bool)

    cleaned = ndimage.binary_closing(
        binary_mask,
        structure=structure
    )

    cleaned = ndimage.binary_fill_holes(cleaned)

    # Connected components
    labeled, number = ndimage.label(cleaned)

    if number == 0:
        return np.zeros(image.shape, dtype=bool)

    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0

    largest = np.argmax(sizes)

    tissue_mask = labeled == largest

    # Remove small irregular regions
    tissue_mask = ndimage.binary_opening(
        tissue_mask,
        structure=np.ones((3, 5), dtype=bool)
    )

    return tissue_mask


# ==========================================
# 3. COLLECT TRAINING SAMPLES
# ==========================================

print("\nCollecting training samples...")

fluid_samples = []
nonfluid_samples = []

total_fluid_pixels = 0
total_retinal_pixels = 0

for subject_idx in range(TRAIN_SUBJECTS):

    print(f"\nProcessing training subject {subject_idx + 1}...")

    images = subjects[0, subject_idx]
    annotations = masks[0, subject_idx]

    for scan_idx in range(images.shape[2]):

        image = normalize_image(
            images[:, :, scan_idx]
        )

        expert_mask = (
            annotations[:, :, scan_idx] == 1
        )

        # Automatically detect retina
        tissue_mask = detect_retinal_tissue(image)

        if not np.any(tissue_mask):
            print(
                f"Scan {scan_idx + 1}: "
                "No retinal tissue detected. Skipping."
            )
            continue

        # Fluid pixels from expert annotations
        fluid_region = expert_mask

        # Non-fluid pixels from automatically
        # detected retinal tissue only
        nonfluid_region = (
            tissue_mask & (~expert_mask)
        )

        fluid = image[fluid_region]
        nonfluid = image[nonfluid_region]

        if len(fluid) == 0 or len(nonfluid) == 0:
            continue

        # Sample fluid pixels
        fluid_count = min(
            len(fluid),
            FLUID_SAMPLES_PER_SCAN
        )

        selected_fluid = rng.choice(
            fluid,
            size=fluid_count,
            replace=False
        )

        # Sample non-fluid pixels
        nonfluid_count = min(
            len(nonfluid),
            NONFLUID_SAMPLES_PER_SCAN
        )

        selected_nonfluid = rng.choice(
            nonfluid,
            size=nonfluid_count,
            replace=False
        )

        fluid_samples.extend(selected_fluid)
        nonfluid_samples.extend(selected_nonfluid)

        # Count pixels for class-prior estimation
        total_fluid_pixels += np.sum(
            fluid_region & tissue_mask
        )

        total_retinal_pixels += np.sum(tissue_mask)

    print(
        f"Subject {subject_idx + 1} collection complete."
    )


# Convert samples to arrays
fluid_samples = np.asarray(
    fluid_samples,
    dtype=np.float32
).reshape(-1, 1)

nonfluid_samples = np.asarray(
    nonfluid_samples,
    dtype=np.float32
).reshape(-1, 1)


print("\nTRAINING DATA SUMMARY")
print("--------------------------------")
print("Fluid samples:", len(fluid_samples))
print("Non-fluid samples:", len(nonfluid_samples))
print("Total retinal pixels:", total_retinal_pixels)

if len(fluid_samples) < N_COMPONENTS:
    raise ValueError("Insufficient fluid samples.")

if len(nonfluid_samples) < N_COMPONENTS:
    raise ValueError("Insufficient non-fluid samples.")


# ==========================================
# 4. ESTIMATE CLASS PRIORS
# ==========================================

print("\nEstimating class priors...")

fluid_prior = (
    total_fluid_pixels /
    (total_retinal_pixels + 1e-12)
)

fluid_prior = np.clip(
    fluid_prior,
    1e-6,
    1 - 1e-6
)

nonfluid_prior = 1.0 - fluid_prior

print("Fluid prior:", fluid_prior)
print("Non-fluid prior:", nonfluid_prior)

np.savez(
    "models/class_priors.npz",
    fluid_prior=fluid_prior,
    nonfluid_prior=nonfluid_prior
)

print("Class priors saved!")


# ==========================================
# 5. TRAIN FLUID GMM
# ==========================================

print("\nTraining fluid GMM...")

fluid_gmm = GaussianMixture(
    n_components=N_COMPONENTS,
    covariance_type="full",
    random_state=RANDOM_STATE,
    n_init=5,
    reg_covar=1e-5
)

fluid_gmm.fit(fluid_samples)

print("Fluid GMM trained successfully!")


# ==========================================
# 6. TRAIN NON-FLUID GMM
# ==========================================

print("\nTraining non-fluid GMM...")

nonfluid_gmm = GaussianMixture(
    n_components=N_COMPONENTS,
    covariance_type="full",
    random_state=RANDOM_STATE,
    n_init=5,
    reg_covar=1e-5
)

nonfluid_gmm.fit(nonfluid_samples)

print("Non-fluid GMM trained successfully!")


# ==========================================
# 7. SAVE TRAINED MODELS
# ==========================================

print("\nSaving trained models...")

joblib.dump(
    fluid_gmm,
    "models/fluid_gmm.pkl"
)

joblib.dump(
    nonfluid_gmm,
    "models/nonfluid_gmm.pkl"
)

print("Fluid GMM saved!")
print("Non-fluid GMM saved!")
print("Class priors saved!")


# ==========================================
# 8. VALIDATION SUBJECT
# ==========================================

print("\nLoading validation subject...")

# Subject 6 is not used for training
validation_subject_idx = 5

validation_images = subjects[
    0, validation_subject_idx
]

validation_masks = masks[
    0, validation_subject_idx
]

valid_scans = [
    i for i in range(validation_masks.shape[2])
    if np.any(validation_masks[:, :, i] == 1)
]

if not valid_scans:
    raise ValueError(
        "No annotated validation scans found."
    )

scan_idx = valid_scans[0]

test_image = normalize_image(
    validation_images[:, :, scan_idx]
)

test_mask = validation_masks[:, :, scan_idx].astype(
    np.uint8
)

print("Validation subject:", validation_subject_idx + 1)
print("Validation scan:", scan_idx + 1)


# ==========================================
# 9. AUTOMATIC VALIDATION ROI
# ==========================================

print("\nDetecting validation retinal tissue...")

test_tissue_mask = detect_retinal_tissue(test_image)

if not np.any(test_tissue_mask):
    raise ValueError(
        "Could not detect retinal tissue in validation image."
    )

rows, cols = np.where(test_tissue_mask)

margin = 10

r1 = max(0, rows.min() - margin)
r2 = min(test_image.shape[0], rows.max() + margin + 1)

c1 = max(0, cols.min() - margin)
c2 = min(test_image.shape[1], cols.max() + margin + 1)

roi_image = test_image[r1:r2, c1:c2]

roi_tissue_mask = test_tissue_mask[r1:r2, c1:c2]

# Expert mask is used only for comparison
roi_expert = test_mask[r1:r2, c1:c2]

print("Automatic ROI shape:", roi_image.shape)


# ==========================================
# 10. GENERATE GMM LIKELIHOOD MAPS
# ==========================================

print("\nGenerating GMM likelihood maps...")

pixels = roi_image.reshape(-1, 1)

fluid_log = fluid_gmm.score_samples(pixels)
nonfluid_log = nonfluid_gmm.score_samples(pixels)

fluid_log = fluid_log.reshape(roi_image.shape)
nonfluid_log = nonfluid_log.reshape(roi_image.shape)


# ==========================================
# 11. CALCULATE RELATIVE FLUID PROBABILITY
# ==========================================

log_fluid = (
    fluid_log + np.log(fluid_prior)
)

log_nonfluid = (
    nonfluid_log + np.log(nonfluid_prior)
)

log_difference = np.clip(
    log_fluid - log_nonfluid,
    -50,
    50
)

fluid_probability = (
    1.0 / (1.0 + np.exp(-log_difference))
)

# Outside automatically detected tissue is not
# considered part of the retinal segmentation region.
fluid_probability[~roi_tissue_mask] = 0.0

print("Probability maps generated!")


# ==========================================
# 12. VISUALIZE GMM RESULTS
# ==========================================

print("\nGenerating visualization...")

fig, axes = plt.subplots(
    1, 4,
    figsize=(20, 6)
)

axes[0].imshow(
    roi_image,
    cmap="gray"
)
axes[0].set_title("Original OCT - Automatic ROI")

axes[1].imshow(
    fluid_probability,
    cmap="hot",
    vmin=0,
    vmax=1
)
axes[1].set_title("Relative Fluid Probability")

axes[2].imshow(
    roi_tissue_mask,
    cmap="gray"
)
axes[2].set_title("Automatic Retinal Tissue Mask")

axes[3].imshow(
    roi_expert,
    cmap="gray"
)
axes[3].set_title("Expert Fluid Annotation")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    "results/images/updated_gmm_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close()


# ==========================================
# 13. DIAGNOSTIC STATISTICS
# ==========================================

print("\nGMM DIAGNOSTIC SUMMARY")
print("=" * 45)

print("Validation subject:", validation_subject_idx + 1)
print("Validation scan:", scan_idx + 1)

print("ROI shape:", roi_image.shape)

inside = roi_expert == 1
outside = (roi_expert == 0) & roi_tissue_mask

if np.any(inside):
    print(
        "Mean probability inside expert fluid:",
        np.mean(fluid_probability[inside])
    )

if np.any(outside):
    print(
        "Mean probability outside expert fluid:",
        np.mean(fluid_probability[outside])
    )

print("\nUPDATED GAUSSIAN MODEL COMPLETE!")
print("Models saved in models/")
print("Visualization saved in results/images/")
