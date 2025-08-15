import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

class ProductEDA:
    def __init__(self, file_path):
        """Initialize the EDA with a CSV file path."""
        self.df = pd.read_csv(file_path)
        if "Link" in self.df.columns:
            self.df.drop(columns=["Link"], inplace=True)
        print("✅ Data loaded successfully!")
    
    def extract_categories(self):
        """Create a Category column based on product names."""
        def extract_category(name):
            name = name.lower()
            if "oil" in name: return "Oil"
            elif "rice" in name: return "Rice"
            elif "maize" in name: return "Maize Flour"
            elif "toilet" in name or "tissue" in name: return "Toilet Paper"
            elif "sauce" in name: return "Sauce"
            else: return "Other"
        
        self.df["Category"] = self.df["Product Name"].apply(extract_category)
        print("\n✅ Categories extracted!")
        return self
    
    def summary_stats(self):
        """Print summary statistics."""
        print("\n Summary statistics:")
        print(self.df.describe())
        return self
    
    def calculate_discounts(self):
        """Calculate discount percentage from old and current prices."""
        self.df["Discount_Percent"] = (
            (self.df["Old Price"] - self.df["Current Price"])
            / self.df["Old Price"] * 100
        ).round(2)
        print("\n✅ Discount percentages calculated!")
        return self
    
    def top_discounts(self, n=10):
        """Display top N products with highest discount percentage."""
        top = self.df.sort_values(by="Discount_Percent", ascending=False).head(n)
        print(f"\n Top {n} discounts:")
        print(top[["Product Name", "Current Price", "Old Price", "Discount_Percent"]])
        return self
    
    def category_price_analysis(self):
        """Show average prices by category."""
        avg_prices = self.df.groupby("Category")[["Current Price", "Old Price"]].mean().reset_index()
        print("\n Average prices by category:")
        print(avg_prices)
        return self
    
    def plot_price_distribution(self):
        """Plot distribution of current prices."""
        plt.figure(figsize=(8,5))
        sns.histplot(self.df["Current Price"], bins=20, kde=True)
        plt.title("Distribution of Current Prices")
        plt.xlabel("Current Price (KES)")
        plt.show()
        return self
    
    def plot_discount_distribution(self):
        """Plot distribution of discount percentages."""
        plt.figure(figsize=(8,5))
        sns.histplot(self.df["Discount_Percent"], bins=20, kde=True, color="orange")
        plt.title("Distribution of Discount Percentages")
        plt.xlabel("Discount %")
        plt.show()
        return self
    
    def plot_category_discounts(self):
        """Plot average discount percentage by category."""
        plt.figure(figsize=(8,5))
        sns.barplot(x="Category", y="Discount_Percent", data=self.df, palette="viridis")
        plt.title("Average Discount % by Category")
        plt.ylabel("Average Discount %")
        plt.show()
        return self
  

    def highest_discount_product(self):
        """Show the product with the highest discount."""
        if "Discount_Percent" not in self.df.columns:
            print(" Please run calculate_discounts() first.")
            return self
        
        top_product = self.df.loc[self.df["Discount_Percent"].idxmax()]
        print("\n🏆 Product with the highest discount:")
        print(top_product[["Product Name", "Current Price", "Old Price", "Discount_Percent", "Category"]])
        return self
    
    def best_value_category(self):
        """Show the category with the highest average discount."""
        if "Discount_Percent" not in self.df.columns:
            print(" Please run calculate_discounts() first.")
            return self
        
        avg_discounts = self.df.groupby("Category")["Discount_Percent"].mean().reset_index()
        best_category = avg_discounts.loc[avg_discounts["Discount_Percent"].idxmax()]
        print("\n Category offering the best value (highest average discount):")
        print(best_category)
        return self
    
    def plot_top_deals(self, n=10):
        """Visualize top N products with highest discount percentage."""
        if "Discount_Percent" not in self.df.columns:
            print("Please run calculate_discounts() first.")
            return self
        
        top_deals = self.df.nlargest(n, "Discount_Percent")
        plt.figure(figsize=(10,6))
        sns.barplot(x="Discount_Percent", y="Product Name", data=top_deals, palette="coolwarm")
        plt.title(f"Top {n} Deals by Discount Percentage")
        plt.xlabel("Discount %")
        plt.ylabel("Product Name")
        plt.show()
        return self


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

class MachineLearningPipeline:
    def __init__(self, file_path, discount_threshold=20):
        self.df = pd.read_csv(file_path)
        self.discount_threshold = discount_threshold
        self.model = None
        self.preprocessor = None
        self.X_train = self.X_test = self.y_train = self.y_test = None
        print("✅ Data loaded for ML!")

    def prepare_data(self, balance=False):
        """Prepare features and target with optional SMOTE balancing."""
        # Create discount % and binary target
        self.df["Discount_Percent"] = (
            (self.df["Old Price"] - self.df["Current Price"]) /
            self.df["Old Price"] * 100
        ).round(2)

        self.df["High_Discount"] = (
            self.df["Discount_Percent"] >= self.discount_threshold
        ).astype(int)

        # Features & target
        features = ["Current Price", "Old Price", "Category"]
        X = self.df[features]
        y = self.df["High_Discount"]

        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Preprocessing steps
        num_features = ["Current Price", "Old Price"]
        num_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        cat_features = ["Category"]
        cat_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        self.preprocessor = ColumnTransformer(
            transformers=[
                ("num", num_transformer, num_features),
                ("cat", cat_transformer, cat_features)
            ]
        )

        self.balance = balance
        print("✅ Data prepared!")
        return self

    def train_model(self, model_type="logistic"):
        """Train model with optional SMOTE in pipeline."""
        if model_type == "logistic":
            clf = LogisticRegression(max_iter=1000)
        elif model_type == "random_forest":
            clf = RandomForestClassifier(n_estimators=100, random_state=42)
        else:
            raise ValueError("Model type not supported. Use 'logistic' or 'random_forest'.")

        if self.balance:
            # Use imblearn Pipeline to integrate SMOTE
            self.model = ImbPipeline(steps=[
                ("preprocessor", self.preprocessor),
                ("smote", SMOTE(random_state=42)),
                ("classifier", clf)
            ])
        else:
            self.model = Pipeline(steps=[
                ("preprocessor", self.preprocessor),
                ("classifier", clf)
            ])

        self.model.fit(self.X_train, self.y_train)
        print(f"✅ {model_type} model trained!")
        return self

    def evaluate_model(self):
        """Evaluate model performance."""
        if not self.model:
            raise ValueError("No model trained. Run train_model() first.")

        y_pred = self.model.predict(self.X_test)
        print("\n Evaluation Metrics:")
        print(f"Accuracy: {accuracy_score(self.y_test, y_pred):.4f}")
        print("\nClassification Report:")
        print(classification_report(self.y_test, y_pred))

        cm = confusion_matrix(self.y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Low", "High"],
                    yticklabels=["Low", "High"])
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title("Confusion Matrix")
        plt.show()
        return self

    def show_feature_importance(self):
        """Show feature importance for RandomForest."""
        if not isinstance(self.model.named_steps["classifier"], RandomForestClassifier):
            print("⚠ Feature importance available only for RandomForest.")
            return self

        clf = self.model.named_steps["classifier"]

        # Get feature names from preprocessing
        num_features = ["Current Price", "Old Price"]
        cat_features = ["Category"]
        feature_names = (
            list(self.preprocessor.named_transformers_["num"].get_feature_names_out(num_features)) +
            list(self.preprocessor.named_transformers_["cat"].named_steps["encoder"].get_feature_names_out(cat_features))
        )

        importances = clf.feature_importances_
        feat_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
        feat_df = feat_df.sort_values(by="Importance", ascending=False)

        plt.figure(figsize=(10, 5))
        sns.barplot(x="Importance", y="Feature", data=feat_df)
        plt.title("Feature Importance")
        plt.show()
        return self
    
    def save_model(self, file_path="ml_model.pkl"):
        """Save the trained pipeline to a file."""
        if not self.model:
            raise ValueError("No model trained. Train the model before saving.")
        joblib.dump(self.model, file_path)
        print(f" Model saved to {file_path}")

    def load_model(self, file_path="ml_model.pkl"):
        """Load a trained pipeline from a file."""
        self.model = joblib.load(file_path)
        print(f" Model loaded from {file_path}")
        return self
