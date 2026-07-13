# SmartStay AI — System Workflow

## End-to-End ML Workflow

```mermaid
flowchart TB
    A["📂 Raw CSV Dataset"] --> B["🔍 Data Loading & Cleaning"]
    B --> C["✅ Schema Validation"]
    C --> D["📊 Exploratory Data Analysis"]
    D --> E["🧹 Data Cleaning\n(duplicates, whitespace)"]
    E --> F["⚙️ Feature Engineering\n(11 derived features)"]
    F --> G["✂️ Train/Test Split\n(80/20 stratified)"]
    G --> H["🔧 Preprocessing Pipeline\n(impute → scale/encode)"]
    H --> I["🤖 Model Training\n(6 classifiers)"]
    I --> J["📈 Cross-Validation\n(5-fold stratified)"]
    J --> K["🔄 Hyperparameter Tuning\n(RandomizedSearchCV)"]
    K --> L["📊 Evaluation\n(F1, ROC-AUC, PR-AUC)"]
    L --> M["🏆 Model Selection\n(composite score)"]
    M --> N["💾 Export Pipeline\n(joblib)"]
    N --> O["📦 Save Artefacts\n(metrics, plots, metadata)"]
    O --> P["🌐 Streamlit Deployment"]
```

## System Architecture

```mermaid
flowchart LR
    subgraph Data["Data Layer"]
        CSV["Hotel_Reservations.csv"]
        Loader["data_loader.py"]
        Validator["validation.py"]
    end

    subgraph Processing["Processing Layer"]
        FeatEng["features.py"]
        Preproc["preprocessing.py"]
    end

    subgraph ML["ML Layer"]
        Trainer["training.py"]
        Evaluator["evaluation.py"]
        Pipeline["smartstay_pipeline.joblib"]
    end

    subgraph App["Streamlit Application"]
        Home["app.py — Home"]
        Analytics["Analytics Dashboard"]
        Predictor["Cancellation Predictor"]
        Evaluation["Model Evaluation"]
        Batch["Batch Prediction"]
        ModelInfo["Model Information"]
    end

    subgraph Config["Configuration"]
        Cfg["config.py"]
    end

    CSV --> Loader --> Validator --> FeatEng --> Preproc --> Trainer
    Trainer --> Evaluator --> Pipeline
    Cfg --> Loader
    Cfg --> Validator
    Cfg --> FeatEng
    Cfg --> Preproc
    Cfg --> Trainer
    Pipeline --> Predictor
    Pipeline --> Batch
    CSV --> Analytics
    Pipeline --> Evaluation
```

## Prediction Flow

```mermaid
flowchart TB
    A["🧑 User Input\n(form or CSV upload)"] --> B["✅ Input Validation\n(ranges, required fields)"]
    B --> C{"Valid?"}
    C -- No --> D["❌ Show Errors"]
    C -- Yes --> E["⚙️ Feature Engineering\n(engineer_features)"]
    E --> F["📐 Ensure Column Order\n(match training schema)"]
    F --> G["🔧 Preprocessing\n(impute, scale, encode)"]
    G --> H["🤖 Model Prediction\n(predict + predict_proba)"]
    H --> I["📊 Calculate Risk Level\n(Low / Medium / High)"]
    I --> J["📋 Display Results\n(class, probability, risk, interpretation)"]
    J --> K["⚠️ Responsible Use Warning"]
```

## Data Pipeline Flow

```mermaid
flowchart LR
    Raw["Raw CSV"] --> Strip["Strip Whitespace\n(columns + values)"]
    Strip --> Schema["Validate Schema\n(19 required columns)"]
    Schema --> Target["Validate Target\n(Canceled / Not_Canceled)"]
    Target --> Quality["Quality Report\n(missing, duplicates, suspicious)"]
    Quality --> Clean["Remove Duplicates"]
    Clean --> DropID["Drop Booking_ID"]
    Clean --> Encode["Encode Target\n(1=Canceled, 0=Not_Canceled)"]
    Encode --> Split["Stratified Split\n(80/20, seed=42)"]
    Split --> FitTrain["Fit Preprocessor\n(training data only)"]
    FitTrain --> Transform["Transform\n(train + test)"]
```
