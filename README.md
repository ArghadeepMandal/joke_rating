# Joke Rating Prediction 

## Predict the rating (-10 to 10) that a user gives to a joke, using 1.1 million known ratings from about 41,000 users on 139 jokes. This is a collaborative filtering problem. The final model stacks a user/joke bias model, a matrix factorization (ALS) model and user/joke statistics in a LightGBM regressor, and reaches a validation RMSE of about 4.04, compared with about 5.17 for the first version.

### 1. Problem statement

The dataset contains anonymous ratings (-10 to 10) given by about 41,000 users to jokes. The training file holds 1.1 million ratings. The test file asks for the ratings the same users give to other jokes they rated. The complete text of all 139 jokes is provided in a separate file.

Given a combination of user and joke, the task is to predict the rating that user gave to that joke.

#### Task: regression (recommendation), predicting Rating for every row of the test set.
#### Evaluation metric: RMSE (root mean squared error). Lower is better.
### 2. Dataset
#### File	Rows	Description
train_199ed2.csv	1,092,059	id, user_id, joke_id, Rating
test_757c55.csv	537,880	id, user_id, joke_id, no rating
jokes.csv	139	joke_id, joke_text
sample_submission_5ms57N3.csv	537,880	Format of the submission file

#### What the data shows:

No missing values and no duplicate (user, joke) pairs. Ratings lie between -10 and 10 (mean 1.76, standard deviation 5.23).
Every test user (40,863) and every test joke (139) also appears in the training data. The test set asks for other pairs of the same users and jokes, which is a standard recommendation setting.
Each user has between 7 and 93 ratings in train (median 17). Each joke has about 7,900 ratings on average.
Users differ a lot in how generously they rate: user averages vary much more (standard deviation about 2.9) than joke averages (about 1.5). Even within one user, ratings vary (about 4.2), which is each user's personal taste.
Joke text is not used as a model input. With only 139 jokes and thousands of ratings each, the joke id carries far more information than the text.
### 3. Approach
Inspection and cleaning: check missing values, duplicates, and how train and test users and jokes relate. No rows are removed.
Exploratory analysis: rating distribution, ratings per user, average rating per joke, and how much variation comes from users, jokes and personal taste.
Bias model: overall mean plus a shrunk offset per user and per joke.
Matrix factorization (ALS): learns a small taste vector per user and per joke on top of the bias model. It needs strong regularization because a user has only about 27 ratings.
Stacking: a LightGBM model combines user statistics (mean, spread, count, min, max), joke statistics, the bias prediction and the ALS prediction. For training rows all of these are built out-of-fold, so a rating never helps predict itself (no leakage).
Validation: a random 80/20 split of the training rows, which imitates the test set (different pairs of the same users and jokes).
Final model: trained on all training data. Predictions are clipped to the valid range of -10 to 10.

### 4. Results

RMSE on the 80/20 validation split (lower is better):

Approach	RMSE
Predicting the average rating	5.239
Version 1: Linear Regression on encoded ids	5.169
Joke average only	4.985
User average only	4.513
Bias model (user and joke offsets)	4.212
Matrix factorization (ALS, rank 10)	4.093
Stacked LightGBM (final)	4.039

Joke ratings are very personal, so a large part of the error cannot be removed. The gain from the bias model alone is already large, and matrix factorization and stacking add smaller improvements.

### 5. Important fixes: what was wrong in version 1
	Problem in version 1	Why it was wrong	Fix
1	user_id, joke_id and a label-encoded id used as numbers in a Linear Regression	These are identifiers, not quantities, so the model learned almost nothing (RMSE 5.15 vs 5.24 for the average)	Per-user and per-joke offsets, matrix factorization and statistics
2	Predictions below 0 were set to 0	Ratings range from -10 to 10, and about 30% are negative	Clip to -10 and 10 only
3	test_size=0.6	Trained on only 40% of the data	80/20 split and a final fit on all data
4	Joke text was label-encoded and then dropped	The text was never used	Documented why the joke id is enough, and kept the file out of the model
5	LabelEncoder fitted separately on test	Codes do not match between train and test	No encoding of identifiers
6	np.object, normalize=True, positional seaborn arguments	Fail on current libraries	Updated code
7	Boxplots of user_id and joke_id, an interrupted barplot over id	Identifiers have no meaningful distribution	Plots of ratings, ratings per user and average rating per joke
8	Hard-coded Colab paths such as /content/train.csv	Only work in one environment	Relative paths

### 6. How to run
bash
git clone <your-repo-url>
cd <repo-name>
pip install pandas numpy scikit-learn lightgbm matplotlib seaborn jupyter
jupyter notebook Joke_rating_corrected.ipynb

Keep the four CSV files in the same folder as the notebook. Running all cells prints the validation scores and writes my_submission_improved.csv. The full run takes about 3 to 4 minutes.

### 7. Repository structure
 Joke_rating_corrected.ipynb        final notebook, split into steps
 train_199ed2.csv
 test_757c55.csv
 jokes.csv
 sample_submission_5ms57N3.csv
 my_submission_jokes_improved.csv  predictions for the test set (the notebook writes it as my_submission_improved.csv)
 README.md

If you keep the first notebook (LR_prediction.ipynb), move it to an old_version/ folder and mention that it contains the problems listed in section 5.

### 8. Future improvements
Tune the matrix factorization (rank, regularization, number of iterations) and the LightGBM settings.
Try other collaborative filtering models, such as SVD++, factorization machines or neural collaborative filtering, and blend them.
Add item-item similarity features (how a user rated jokes similar to the target joke).
Use the joke text (for example TF-IDF or sentence embeddings) as extra joke features.
9. Tech stack

Python, pandas, NumPy, scikit-learn, LightGBM, Matplotlib, Seaborn, Jupyter Notebook.
