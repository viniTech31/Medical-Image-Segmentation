import numpy as np
import nibabel as nib
from pathlib import Path
from scipy.ndimage import zoom

# Project folders
DATA_DIR = Path("datasets")
OUTPUT_DIR = Path("outputs/preprocessed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 128

MODALITIES = ["t1n", "t1c", "t2w", "t2f"]


def load_volume(folder, modality):

    files = list(folder.glob(f"*-{modality}.nii.gz"))

    if not files:
        raise FileNotFoundError(
            f"Missing {modality} file in {folder}"
        )

    return nib.load(str(files[0])).get_fdata(
        dtype=np.float32
    )


def normalize(image):

    nonzero = image[image > 0]

    if len(nonzero) == 0:
        return image

    low, high = np.percentile(nonzero, [1, 99])

    if high <= low:
        return np.zeros_like(image)

    image = np.clip(image, low, high)

    return (image - low) / (high - low)


def resize_image(image, order):

    h, w = image.shape

    return zoom(
        image,
        (IMAGE_SIZE / h, IMAGE_SIZE / w),
        order=order
    )


def process_patient(patient_name):

    folder = DATA_DIR / patient_name

    print(f"\nProcessing {patient_name}...")

    modalities = []

    for modality in MODALITIES:

        volume = load_volume(folder, modality)
        volume = normalize(volume)

        modalities.append(volume)

    mask = load_volume(folder, "seg")

    shape = modalities[0].shape

    for volume in modalities:

        if volume.shape != shape:
            raise ValueError(
                "MRI modality dimensions do not match"
            )

    if mask.shape != shape:
        raise ValueError(
            "MRI and mask dimensions do not match"
        )

    images = []
    masks = []

    for i in range(shape[2]):

        image_slices = []

        for volume in modalities:

            slice_img = volume[:, :, i]

            slice_img = resize_image(
                slice_img, order=1
            )

            image_slices.append(slice_img)

        combined = np.stack(image_slices, axis=0)

        mask_slice = mask[:, :, i]

        mask_slice = resize_image(
            mask_slice, order=0
        )

        mask_slice = (mask_slice > 0).astype(
            np.float32
        )

        images.append(combined)
        masks.append(mask_slice)

    images = np.asarray(images, dtype=np.float32)
    masks = np.asarray(masks, dtype=np.float32)

    print("Images:", images.shape)
    print("Masks:", masks.shape)

    return images, masks


def save_patient(patient_name):

    images, masks = process_patient(patient_name)

    output_file = OUTPUT_DIR / f"{patient_name}.npz"

    np.savez_compressed(
        output_file,
        images=images,
        masks=masks
    )

    print("Saved:", output_file)


def main():

    patients = [
        "patient_00014",
        "patient_00019",
        "patient_00031"
    ]

    for patient in patients:

        save_patient(patient)

    print("\nPREPROCESSING COMPLETED!")

    print("\nSaved files:")
    print("patient_00014.npz - Training")
    print("patient_00019.npz - Validation")
    print("patient_00031.npz - Testing")


if __name__ == "__main__":
    main()