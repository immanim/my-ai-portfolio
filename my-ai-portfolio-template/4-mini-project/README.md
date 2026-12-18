# 4-mini-project
https://my-ai-portfolio-wappu8pvvm3tepiwqfnenoq.streamlit.app/

# Problem Statement – Phishing Email Detector

## Project Overview
This project is an AI-based Phishing Email Detector that identifies whether an email is legitimate or a phishing attempt.

The system uses machine learning techniques to analyze email information and classify emails into two categories:
- Phishing
- Legitimate

## Objectives
- Detect phishing emails automatically.
- Identify suspicious email content.
- Improve email security using Artificial Intelligence.
- Reduce the risk of online phishing attacks.

## Dataset

The project uses a synthetic email dataset named `emails.csv`.

The dataset contains the following columns:

| Column | Description |
|---|---|
| email_id | Unique email ID |
| sender | Sender email address |
| subject | Email subject |
| body | Email content |
| has_link | Indicates whether the email contains a link |
| label | Phishing or Legitimate |

## Application File

The project includes an `app.py` Python file that runs the phishing email detection application.

**Main functionalities:**
- Accepts email input from users.
- Analyzes email content.
- Uses the trained machine learning model for prediction.
- Displays whether the email is Phishing or Legitimate.

## Project Files

- `emails.csv` – Email dataset.
- `app.py` – Main application file.
- `README.md` – Project documentation.
- `requirements.txt`.
  
## Technologies Used
- Python
- Artificial Intelligence
- Machine Learning
- Pandas
- NumPy
- Scikit-learn
- Google Colab / Jupyter Notebook

## Project Workflow
1. Collect the email dataset.
2. Load and explore the dataset.
3. Clean and preprocess email text.
4. Extract useful features from email content.
5. Train a machine learning model.
6. Test the model using sample emails.
7. Predict whether an email is phishing or legitimate.

## Expected Output
The system classifies an input email as:

- **Phishing:** The email may be fraudulent or suspicious.
- **Legitimate:** The email is classified as normal.

## Applications
- Email security systems
- Cybersecurity
- Spam and phishing detection
- Online fraud prevention

## Future Enhancements
- Develop a web-based email detection application.
- Integrate real-time email analysis.
- Improve prediction accuracy.
- Add URL and attachment analysis.

## Author
Immanuvel, Mechatronics Engineering Student.

## Conclusion
This project demonstrates how Artificial Intelligence and Machine Learning can be used to identify phishing emails and improve cybersecurity.
