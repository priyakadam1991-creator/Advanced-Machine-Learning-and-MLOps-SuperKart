SUPERCART MLOPS PYTHON FILES

1. Extract this ZIP into the root of your GitHub repository.
2. Place your SuperKart CSV dataset in: data/raw/
3. Install dependencies:
   pip install -r requirements.txt
4. Run in this order:
   python src/validate_data.py
   python src/prepare_data.py
   python src/train_model.py

Expected target column: Sales or Item_Outlet_Sales.
The training script compares Random Forest, Extra Trees and Gradient Boosting
using a fixed train/test split, selects the lowest-RMSE model, and saves:
- models/best_model.pkl
- artifacts/experiment_results.json

Note: These scripts assume a tabular CSV regression dataset. Review your
dataset's target column and the existing GitHub Actions workflow before use.
