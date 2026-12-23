import cv2


class PCBImagePreprocessor:

    def preprocess(self, sample):

        template = sample["template"]
        test = sample["test"]

        # Check image dimensions
        if template.shape != test.shape:
            raise ValueError(
                f"Image dimensions do not match: "
                f"{template.shape} vs {test.shape}"
            )

        # Convert images to grayscale
        template_gray = cv2.cvtColor(
            template, cv2.COLOR_BGR2GRAY
        )

        test_gray = cv2.cvtColor(
            test, cv2.COLOR_BGR2GRAY
        )

        # Calculate absolute difference
        difference = cv2.absdiff(
            template_gray,
            test_gray
        )

        return {
            "image_id": sample["image_id"],
            "template_gray": template_gray,
            "test_gray": test_gray,
            "difference": difference,
            "annotations": sample["annotations"],
            "split": sample["split"]
        }