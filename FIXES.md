# Repair notes
- Original ZIP contained only churn_model_pipeline_old.pkl. Its first pickle frame declared 2314885530818446474 bytes, although the whole file was 1061598 bytes.
- Rebuilt the complete pipeline from the included CSV using the notebook's selected hyperparameters; did not rerun the 270-fit grid search.
- Verified model round-trip and matching probabilities on all 1409 test rows; also tested app prediction function on default form inputs (No, 0.3166).
- Streamlit was not installed in the repair environment; browser UI was not tested.
- Added a repeatable training script, pinned model dependencies, binary Git attributes, improved model path and error messages.
- Original Git metadata and corrupted backup excluded. No remote GitHub changes made.
