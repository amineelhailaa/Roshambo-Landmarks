# roshambo-landmarks

Recognises rock, paper and scissors from a photo or webcam image of a hand. It is meant to run in a web page.

It works in two steps. [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker), which is already trained, finds 21 points on the hand. A small neural network trained here then reads the gesture from these points, without ever seeing the image.

There are four answers: `rock`, `paper`, `scissors` and `none`. The network has only the first three as outputs. The answer is `none` when no hand is found or when the network isn't confident enough.

## Data

The images come from the [Rock Paper Scissors Hand Gestures Dataset](https://www.kaggle.com/datasets/ceciledoriskaldjob/rock-paper-scissors-hand-gestures-image-dataset): 30,503 files in three versions that overlap. It needs some work before it can be used:

- **Wrong labels.** In v1 and v2, the `paper_back` and `rock_back` photos are filed under scissors. In the YOLO version, the classes of the `paper_#`, `stone_#` and `scissor_#` photos are mixed up. The file names are right, so they decide.
- **Copies.** The same photos appear in several versions, and some series are bursts of nearly identical frames. Copies are removed.
- **Leaks.** Some photos are in both the training and the evaluation folders. The data is split again, by scene instead of by image.
- **Swapped colours.** Red and blue are swapped in the v2 crops.

There are two test sets: webcam captures, close to the real use, and computer-generated hands on a white background, which are much easier.

## Notebooks

| Notebook | Purpose | Output |
| --- | --- | --- |
| `01_load_data.ipynb` | Download the dataset and list its images | `data/index.csv` |
| `02_clean_data.ipynb` | Correct labels, remove copies, split by scene | `data/clean.csv` |
| `03_extract_landmarks.ipynb` | Find the 21 points of each hand | `data/landmarks.parquet`, `data/no_hand.parquet` |
| `04_training.ipynb` | Train and export the network | `model.onnx`, `model.pt`, `config.json` |
| `05_evaluation.ipynb` | Score the exported model and show its mistakes | `metrics.json`, `confusion_matrix.png` |
| `06_save_to_huggingface.ipynb` | Publish the model with its metrics, and the processed data | Hugging Face model and dataset repositories |
| `07_inference.ipynb` | Load the published model and read the gesture in `img-test.png` | The answer |

The first six notebooks run in this order. The last one works on its own, with the model from Hugging Face. Data, models and metrics are not tracked in git.

Three places are worth a look while running them: the contradicting labels in notebook 2, the strips of background where a hand was seen in notebook 3, and the suspicious labels in notebook 4.

## Running it

**On a rented machine (vast.ai).** Upload the notebooks to Jupyter and run them in order. The first one installs the missing packages. MediaPipe runs on the CPU here and the network is tiny, so many CPU cores help more than a big GPU. Allow about 10 GB of disk space.

If MediaPipe doesn't start because of a missing system library:

```bash
apt-get update && apt-get install -y libgl1 libglib2.0-0 libegl1 libgles2 libportaudio2
```

**Locally**, with Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run jupyter lab
```

Notebook 6 asks for a Hugging Face token with write access. It is typed into a hidden field and not saved in the notebook. The model and dataset repositories are created as private.

## API

`api/` serves the published model with FastAPI, in a Docker container. It reads one picture at a time, with the same steps as notebook 7.

The gesture model is not in git, because its repository is private. The container downloads it when it starts, with a Hugging Face token that only needs read access to `amineelhailaa/roshambo-landmarks`. On a hosting service, the token goes in an environment variable called `HF_TOKEN`. On a computer, it goes in a file called `.env` next to `compose.yaml`, which git ignores:

```
HF_TOKEN=your_token
```

Then build and start it:

```bash
docker compose up --build -d
```

| Address | Answer |
| --- | --- |
| `GET /` | A page to try it with a picture or the camera |
| `POST /predict` | The gesture and its confidence |
| `GET /health` | Whether the server is running |
| `GET /docs` | The documentation FastAPI generates |

```bash
curl -F "file=@img-test.png" http://localhost:8000/predict
# {"gesture":"scissors","confidence":0.9971}
```

Browsers only open the camera on `localhost` or over https.

Pictures can be up to 10 MB and 25 megapixels. Those larger than 1920 pixels are shrunk first, which keeps the memory under 300 MB.

## Limitations

- Other gestures, such as a thumbs up, can be mistaken for one of the three. The dataset has no examples to train on or to measure this.
- The webcam test shows a single person in one room.

## Licences

The dataset is under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), by Cecile Doris Kaldjob. The model page credits it, and the trained model is published under the same licence.
