# Abigail Ray || ECON 3916 || Regularization: Buying Bias to Sell Variance

## Objective
I tested whether penalised regression (LASSO and Ridge) could beat ordinary least squares when there are far more predictors than useful signal, and I checked what LASSO actually selected against a known truth.

## Methodology
- Simulated a dataset with 150 rows and 200 standard-normal predictors, where only the first 5 had nonzero coefficients. I split it 70/30, which left 105 training rows, fewer than the number of predictors.
- Fitted OLS, LASSO and Ridge on the training rows. LASSO and Ridge each sat in a pipeline with a StandardScaler and chose their own penalty by 5-fold cross-validation.
- Compared training MSE, test MSE and the number of nonzero coefficients for all three models.
- Traced the LASSO coefficient path over 60 penalties and recorded where the true predictors and the first noise variable entered.
- Chose the LASSO penalty again with GridSearchCV over 21 penalties from 0.01 to 1, using shuffled 5-fold CV with a new scaler fitted inside every fold, and plotted the CV curve.
- Scored LASSO's selected variables against the known true set.
- Built a second design where one predictor was a near-copy of a true one (correlation 0.9985), with both having real effects, and compared how LASSO and Ridge handled the pair.
- Wrote my own prompt asking an AI for a cross-validation loop over the penalty, then checked its chosen lambda and CV MSE against my GridSearchCV results.

## Key Findings
- **Test MSE:** OLS 12.9587, Ridge 10.1128, LASSO 1.4219. OLS fit the training rows perfectly and did badly on new data. Both penalties traded a little bias for a large cut in variance. LASSO gained the most because it could set most of the 195 noise coefficients to zero, while Ridge only shrinks them.
- **LASSO path:** all five true predictors were in from step 6, and the first noise variable entered at step 17. On this design the true signal separated cleanly from the noise.
- **Cross-validation:** with the scaler fitted inside every fold, CV chose lambda = 0.1995 with a CV MSE of 1.5502.
- **Selection:** LASSO found 5 of 5 true predictors but also kept 11 false positives. It is good for prediction, but its selected set shouldn't be read as the list of variables that truly matter.
- **Near-duplicate predictors:** LASSO put 4.462 on one predictor and zero on the other. Ridge split the weight, 1.618 and 1.609. Neither recovered the true coefficients of 3.0 and 2.0. LASSO's choice is fine when two columns measure the same thing, and Ridge's split is safer when they are different things.
- **AI-written CV loop:** I went 2 rounds. The AI's function matched my results in every printed digit: lambda 0.1995 and CV MSE 1.5502 on all 21 penalties, and lambda 0.1585 and CV MSE 1.5810 on every second penalty.
