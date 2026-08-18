# import argparse
# from pathlib import Path

# import cv2
# import numpy as np
# import torch

# from model import CatDogCNN



# LABELS = {0: "cat", 1: "dog"}
# image_path = rf"C:\Users\danis\Desktop\code_123\9dbca287-2bfc-4321-82bd-df3d9d56e3fe.png"


# def preprocess_image(image_path):
#     image = cv2.imread(str(image_path))
#     if image is None:
#         raise FileNotFoundError(f"Image not found: {image_path}")

#     image = cv2.resize(image, (64, 64))
#     image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#     image = image.astype(np.float32) / 255.0
#     image = np.transpose(image, (2, 0, 1))
#     image = torch.from_numpy(image).float().unsqueeze(0)
#     return image


# def main():
#     parser = argparse.ArgumentParser(description="Predict whether an image is a cat or dog.")
#     parser.add_argument("image_path", nargs="?", default=image_path, help="Path to the image file")
#     parser.add_argument(
#         "--model",
#         default=str(Path(__file__).resolve().parent / "cat_dog_model.pth"),
#         help="Path to the trained model file",
#     )
#     args = parser.parse_args()

#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     model = CatDogCNN().to(device)
#     model.load_state_dict(torch.load(args.model, map_location=device))
#     model.eval()

#     image = preprocess_image(args.image_path).to(device)

#     with torch.no_grad():
#         logits = model(image)
#         probabilities = torch.softmax(logits, dim=1)[0]
#         predicted_index = int(logits.argmax(dim=1).item())
#         confidence = float(probabilities[predicted_index].item())

#     label = LABELS.get(predicted_index, str(predicted_index))
#     print(f"Prediction: {label} ({confidence * 100:.2f}%)")
#     if label == "dog":
#       cv2.imshow("Prediction: Dog", cv2.imread(image_path))
#       cv2.waitKey(0)
#       cv2.destroyAllWindows()    
#     else:
#         cv2.imshow("Prediction: Cat", cv2.imread(image_path))
#         cv2.waitKey(0)
#         cv2.destroyAllWindows()  


# if __name__ == "__main__":
#     main()


import cv2
import numpy as np
import torch

from model import CatDogCNN


LABELS = {
    0: "cat",
    1: "dog"
}


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


model = CatDogCNN().to(device)

model.load_state_dict(
    torch.load(
        "cat_dog_model.pth",
        map_location=device
    )
)

model.eval()


def preprocess_image(image):

    if image is None:
        raise ValueError("No image provided")

    if hasattr(image, "convert"):
        image = np.array(image.convert("RGB"))
    else:
        image = np.asarray(image)

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[-1] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    elif image.shape[-1] == 1:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    image = cv2.resize(
        image,
        (64, 64)
    )

    image = image.astype(
        np.float32
    ) / 255.0

    image = np.transpose(
        image,
        (2, 0, 1)
    )

    image = torch.from_numpy(
        image
    ).float()

    image = image.unsqueeze(0)

    return image


def predict(image):

    if image is None:
        return {
            "cat": 0.0,
            "dog": 0.0
        }

    image = preprocess_image(image)

    image = image.to(device)

    with torch.no_grad():

        logits = model(image)

        probabilities = torch.softmax(
            logits,
            dim=1
        )[0]

    return {
        "cat": float(probabilities[0]),
        "dog": float(probabilities[1])
    }