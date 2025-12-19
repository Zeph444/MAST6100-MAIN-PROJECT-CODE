# MAST6100 Main Project: Credit Card Fraud Detection 
# Chosen Models: GLM, Random Forest, XGBoost, H2O Deep Learning
# Metrics: ROC-AUC, PR-AUC, F1
# Extras: ROC plot, PR plot (legend fixed), threshold optimisation
# H2O: stays active thoughout the entire code



# 0) Install/load packages

#This stage was required in order to download the necessary software to run the code. Also, note that for the H2O,Java needs to be 64bit
pkgs <- c("caret","glmnet","randomForest","xgboost","h2o","pROC","PRROC")
for (p in pkgs) {
  if (!require(p, character.only = TRUE)) {
    install.packages(p, dependencies = TRUE)
    library(p, character.only = TRUE)
  }
}


# 1) Reproducibility
# This is done to ensure the code can yield the same (or at least similar due to the randomness of models) result multiple times on end
set.seed(2010)


# 2) Start H2O (keep alive throughout the code)

h2o.init(nthreads = -1, max_mem_size = "8G")


# 3) Load dataset


setwd("C:/Users/Hyrul/Downloads")  

data <- read.csv("creditcard.csv")
data$Class <- factor(data$Class, levels = c(0,1))

# --------------------------
# 4) Train/Test split (80/20)
# --------------------------
trainIndex <- caret::createDataPartition(data$Class, p = 0.8, list = FALSE)
train <- data[trainIndex, ]
test  <- data[-trainIndex, ]


# 5) Scale only Time & Amount

pre_proc <- caret::preProcess(train[, c("Time","Amount")], method = c("center","scale"))
train_scaled <- train
test_scaled  <- test
train_scaled[, c("Time","Amount")] <- predict(pre_proc, train[, c("Time","Amount")])
test_scaled[,  c("Time","Amount")] <- predict(pre_proc, test[,  c("Time","Amount")])


y_true <- as.integer(test_scaled$Class) - 1

feature_cols <- setdiff(names(train_scaled), "Class")


# 6) GLM (weighted)

x_train <- model.matrix(Class ~ . - 1, train_scaled)
x_test  <- model.matrix(Class ~ . - 1, test_scaled)
y_train <- train_scaled$Class

w <- ifelse(y_train == 1, 100, 1)
cv_glm <- glmnet::cv.glmnet(x_train, y_train, family = "binomial", weights = w)
glm_probs <- as.numeric(predict(cv_glm, x_test, s = "lambda.min", type = "response"))


# 7) Random Forest (balanced)

class_counts <- table(train_scaled$Class)
min_class <- min(class_counts)

rf_model <- randomForest(
  Class ~ .,
  data = train_scaled,
  ntree = 300,
  sampsize = rep(min_class, 2)
)

rf_probs <- as.numeric(predict(rf_model, test_scaled, type = "prob")[, "1"])


# 8) XGBoost (scale_pos_weight)

dtrain <- xgb.DMatrix(as.matrix(train_scaled[, feature_cols]),
                      label = as.numeric(train_scaled$Class) - 1)
dtest  <- xgb.DMatrix(as.matrix(test_scaled[, feature_cols]),
                      label = as.numeric(test_scaled$Class) - 1)

pos <- sum(as.numeric(train_scaled$Class) - 1 == 1)
neg <- sum(as.numeric(train_scaled$Class) - 1 == 0)

params <- list(
  objective = "binary:logistic",
  eval_metric = "auc",
  scale_pos_weight = neg / pos,
  nthread = 1
)

xgb_model <- xgb.train(params, dtrain, nrounds = 100, verbose = 0)
xgb_probs <- as.numeric(predict(xgb_model, dtest))


# 9) H2O Deep Learning

train_h2o <- as.h2o(train_scaled)
test_h2o  <- as.h2o(test_scaled)

dl_model <- h2o.deeplearning(
  x = feature_cols,
  y = "Class",
  training_frame = train_h2o,
  hidden = c(32,16),
  epochs = 30,
  balance_classes = TRUE,
  seed = 2010
)

dl_pred <- as.data.frame(h2o.predict(dl_model, test_h2o))
dl_probs <- if ("p1" %in% names(dl_pred)) dl_pred$p1 else dl_pred[, ncol(dl_pred)]


# 10) Clean vectors

clean <- function(y,p) {
  idx <- which(is.finite(p))
  list(y=y[idx], p=p[idx])
}

glm_c <- clean(y_true, glm_probs)
rf_c  <- clean(y_true, rf_probs)
xgb_c <- clean(y_true, xgb_probs)
dl_c  <- clean(y_true, dl_probs)


# 10.5) Threshold optimisation helpers (F1)

f1_at_t <- function(y, p, t){
  yhat <- ifelse(p >= t, 1, 0)
  TP <- sum(yhat == 1 & y == 1)
  FP <- sum(yhat == 1 & y == 0)
  FN <- sum(yhat == 0 & y == 1)
  
  prec <- ifelse(TP + FP == 0, 0, TP / (TP + FP))
  rec  <- ifelse(TP + FN == 0, 0, TP / (TP + FN))
  ifelse(prec + rec == 0, 0, 2 * prec * rec / (prec + rec))
}

best_threshold_f1 <- function(y, p, grid = seq(0.01, 0.99, by = 0.01)){
  f1s <- sapply(grid, function(t) f1_at_t(y, p, t))
  best_i <- which.max(f1s)
  list(best_t = grid[best_i], best_f1 = f1s[best_i], grid = grid, f1s = f1s)
}

opt_glm <- best_threshold_f1(glm_c$y, glm_c$p)
opt_rf  <- best_threshold_f1(rf_c$y,  rf_c$p)
opt_xgb <- best_threshold_f1(xgb_c$y, xgb_c$p)
opt_dl  <- best_threshold_f1(dl_c$y,  dl_c$p)

opt_table <- data.frame(
  Model = c("GLM", "Random Forest", "XGBoost", "H2O Deep Learning"),
  Best_Threshold = c(opt_glm$best_t, opt_rf$best_t, opt_xgb$best_t, opt_dl$best_t),
  Best_F1 = c(opt_glm$best_f1, opt_rf$best_f1, opt_xgb$best_f1, opt_dl$best_f1)
)
opt_table[, c("Best_Threshold","Best_F1")] <- round(opt_table[, c("Best_Threshold","Best_F1")], 4)
print(opt_table)


# 11) ROC + AUC

roc_glm <- roc(glm_c$y, glm_c$p, levels=c(0,1), direction="<")
roc_rf  <- roc(rf_c$y,  rf_c$p,  levels=c(0,1), direction="<")
roc_xgb <- roc(xgb_c$y, xgb_c$p, levels=c(0,1), direction="<")
roc_dl  <- roc(dl_c$y,  dl_c$p,  levels=c(0,1), direction="<")

auc_glm <- as.numeric(pROC::auc(roc_glm))
auc_rf  <- as.numeric(pROC::auc(roc_rf))
auc_xgb <- as.numeric(pROC::auc(roc_xgb))
auc_dl  <- as.numeric(pROC::auc(roc_dl))


# 12) Metrics at threshold = 0.5

metrics <- function(y,p,t=0.5){
  yhat <- ifelse(p>=t,1,0)
  TP <- sum(yhat==1 & y==1)
  FP <- sum(yhat==1 & y==0)
  FN <- sum(yhat==0 & y==1)
  prec <- ifelse(TP+FP==0, 0, TP/(TP+FP))
  rec  <- ifelse(TP+FN==0, 0, TP/(TP+FN))
  f1 <- ifelse(prec+rec==0,0,2*prec*rec/(prec+rec))
  pr <- pr.curve(p[y==1], p[y==0])
  c(F1=f1, PR_AUC=pr$auc.integral)
}


# 13) ROC plot

plot(roc_glm, col="blue", lwd=2, main="ROC Curves")
lines(roc_rf, col="darkgreen", lwd=2)
lines(roc_xgb, col="red", lwd=2)
lines(roc_dl, col="purple", lwd=2)

legend("bottomright",
       c("GLM","RF","XGBoost","Deep Learning"),
       col=c("blue","darkgreen","red","purple"),
       lwd=2, bty="n")


# 14) PR plot 

pr_glm <- pr.curve(glm_c$p[glm_c$y==1], glm_c$p[glm_c$y==0], curve=TRUE)
pr_rf  <- pr.curve(rf_c$p[rf_c$y==1],   rf_c$p[rf_c$y==0],   curve=TRUE)
pr_xgb <- pr.curve(xgb_c$p[xgb_c$y==1], xgb_c$p[xgb_c$y==0], curve=TRUE)
pr_dl  <- pr.curve(dl_c$p[dl_c$y==1],   dl_c$p[dl_c$y==0],   curve=TRUE)

plot(pr_glm$curve[,1], pr_glm$curve[,2], type="l",
     col="blue", lwd=2, xlab="Recall", ylab="Precision",
     main="Precision–Recall Curves")
lines(pr_rf$curve[,1],  pr_rf$curve[,2],  col="darkgreen", lwd=2)
lines(pr_xgb$curve[,1], pr_xgb$curve[,2], col="red", lwd=2)
lines(pr_dl$curve[,1],  pr_dl$curve[,2],  col="purple", lwd=2)

legend("bottomleft",
       c("GLM","RF","XGBoost","Deep Learning"),
       col=c("blue","darkgreen","red","purple"),
       lwd=2, bty="n")

# --- Metrics at threshold 0.5 ---
m_glm <- metrics(glm_c$y, glm_c$p, t = 0.5)
m_rf  <- metrics(rf_c$y,  rf_c$p,  t = 0.5)
m_xgb <- metrics(xgb_c$y, xgb_c$p, t = 0.5)
m_dl  <- metrics(dl_c$y,  dl_c$p,  t = 0.5)

results <- data.frame(
  Model   = c("GLM (weighted)","Random Forest (balanced)","XGBoost (spw)","H2O Deep Learning"),
  ROC_AUC = c(auc_glm, auc_rf, auc_xgb, auc_dl),
  PR_AUC  = c(m_glm["PR_AUC"], m_rf["PR_AUC"], m_xgb["PR_AUC"], m_dl["PR_AUC"]),
  F1      = c(m_glm["F1"],     m_rf["F1"],     m_xgb["F1"],     m_dl["F1"])
)

results_print <- results
results_print[, -1] <- round(results_print[, -1], 4)
print(results_print)


# 15) Combined summary: F1 at 0.5 + Best threshold + Best F1

summary_table <- data.frame(
  Model = c("GLM (weighted)","Random Forest (balanced)","XGBoost (spw)","H2O Deep Learning"),
  ROC_AUC = c(auc_glm, auc_rf, auc_xgb, auc_dl),
  PR_AUC  = c(m_glm["PR_AUC"], m_rf["PR_AUC"], m_xgb["PR_AUC"], m_dl["PR_AUC"]),
  F1_at_0.5 = c(m_glm["F1"], m_rf["F1"], m_xgb["F1"], m_dl["F1"]),
  Optimal_Threshold = c(opt_glm$best_t, opt_rf$best_t, opt_xgb$best_t, opt_dl$best_t),
  F1_at_Optimal = c(opt_glm$best_f1, opt_rf$best_f1, opt_xgb$best_f1, opt_dl$best_f1)
)

summary_print <- summary_table
summary_print[, -1] <- round(summary_print[, -1], 4)
print(summary_print)




