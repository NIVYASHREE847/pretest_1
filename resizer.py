import cv2
import albumentations as A
import os

transform = A.Compose([
    A.Rotate(limit=20,p=0.7),

    A.RandomBrightnessContrast(
        brightness_limit=0.3,
        contrast_limit=0.3,
        p=0.7
    ),

    A.GaussianBlur(blur_limit=(3,5),p=0.4),

    A.Affine(
        scale=(0.8,1.2),
        translate_percent=(0.05,0.05),
        rotate=(-10,10),
        p=0.5
    ),

    A.Perspective(scale=(0.02,0.03),p=0.5),

    A.GaussNoise(p=0.3),

    A.Resize(128,128)
])

input_folder="dataset/seed"
output_folder="dataset/augumented"

os.makedirs(output_folder, exist_ok=True)

for filename in os.listdir(input_folder):
    img_path=os.path.join(input_folder, filename)
    image=cv2.imread(img_path)

    for i in range(50):
        augmented=transform(image=image)["image"]

        save_path=os.path.join(
            output_folder,
            f"{filename.split('.')[0]}_{i}.jpg"
        )

        cv2.imwrite(save_path,augmented)
print("Done")