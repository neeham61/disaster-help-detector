DISASTER HELP-REQUEST DETECTOR - project files
================================================

Files in this zip
  Disaster_Help_Request_Detector.ipynb  -> upload to Google Colab (the full notebook)
  app.py                                -> Gradio web app for Hugging Face Spaces
  requirements.txt                      -> packages for the Space (see note below)
  prepare_dataset.py                    -> (optional) combine the 3 parquet files into one CSV

NOT in this zip
  The dataset (it is downloaded when you run the notebook). The notebook tries, in this order:
    1. https://crisisnlp.qcri.org/data/humaid/humaid_data_all.zip
    2. Hugging Face copy: https://huggingface.co/datasets/QCRI/HumAID-all  (3 parquet files, automatic)
  If both fail, download the 3 .parquet files from the Hugging Face page (Files and versions -> data)
  and upload them to the Colab folder "data/", then run the notebook cell again.

  prepare_dataset.py -> optional: combines the 3 parquet files into one humaid_all.csv on your PC.
  After the notebook runs, it creates the cleaned dataset file to submit:
    outputs/humaid_6class.csv
  and the trained models (outputs/saved_models.zip).

IMPORTANT: requirements.txt
  The notebook writes its own requirements.txt (outputs/requirements.txt) that pins the
  SAME scikit-learn version used to train your .pkl file. Use THAT one in your Space.
  The file in this zip is only a starting copy (Gradio 6.32.0 is the version the app was tested with).

Order of work
  1. Colab: upload the notebook, set GPU (T4), run with QUICK_TEST = True.
  2. Fix any error, then set QUICK_TEST = False and "Restart and run all".
  3. Download the files the notebook offers at the end.
  4. Deploy app.py on Hugging Face Spaces (Part D will explain every click).
