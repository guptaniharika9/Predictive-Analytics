#Contest 1 - Group 39 - Predicting fundability of startups in kickstarter

#load libraries
library(tidyverse)

#setwd("C:/Users/saket/Downloads/Contest")

#load data files
train_x <- read_csv("small_training_X.csv")
train_y <- read_csv("small_training_y.csv")

test_x <- read_csv("ks_test_X.csv")
test_y <- read_csv("ks_test_y_FAKE.csv")

#join the small_training y to the small_training x file
#also turn two of the target variables into factors
train <- train_x %>%
  left_join(train_y, by = "id") %>%
  mutate(success = as.factor(success)) %>%
  mutate(original_set = "tr")

summary(train)

test <- test_x %>%
  left_join(test_y, by = "id") %>%
  mutate(success = as.factor(success)) %>%
  mutate(original_set = "te")

summary(test)

#stack the training and test data
all_data <- rbind(train, test)
summary(all_data)


#Level 1 Features: Goal
#Level 2: duration_campaign = Deadline - Launched, state (from location_slug), and category_parent,is_logo pic 
#Level 3: creator_count (Like prod_count), num_faces (NumProjects+Numcreators), minage_creator
# Least AIC + Highest accuracy

# Feature Engineering
all_data <- all_data %>%
  mutate(campaign_duration = deadline - launched_at) %>%
  mutate(state = substr(location_slug, nchar(location_slug) - 1, nchar(location_slug))) %>%
  mutate(numfaces_total = numfaces_creator + numfaces_project) %>%
  mutate(female_project = ifelse(female_project == 0, "NO", "YES"),
         female_project = ifelse(female_project == "NO", 0, 1)) %>%
  mutate(isLogoPic = ifelse(is.na(isLogoPic), "NO", isLogoPic),
         isLogoPic = ifelse(isLogoPic == "NO", 0, isLogoPic))


# Let's split back into training/test
data_test <- all_data %>%
  filter(original_set == 'te') %>%
  select(-original_set)

data_labeled <- all_data %>%
  filter(original_set == 'tr') %>%
  select(-original_set)


#Split the training data into training and validation
# This code selects 70% of the instances
set.seed(10)
train_insts = sample(nrow(data_labeled), .7*nrow(data_labeled))


#then splits the labeled data into training/valid
data_train <- data_labeled[train_insts,]
data_valid <- data_labeled[-train_insts,]


# Create logistic regression model
log_mod <- glm(success~goal , data = data_train, family = "binomial")
summary(log_mod)

#create a simple model to predict success and generate predictions in the test data
log_preds <- predict(log_mod, newdata = data_valid, type = "response")
summary(log_preds)

#make binary classifications (make sure to check for NAs!)
classifications_success <- ifelse(log_preds > 0.445, "YES", "NO")
classifications_success <- ifelse(is.na(classifications_success), "NO", classifications_success)
summary(classifications_success)

#Defining accuracy function to measure our results:
accuracy <- function(actuals, predictions){
  
  #check if the actuals and predictions match
  #note - they have to be in EXACTLY the same format
  is_correct <- ifelse(actuals == predictions, 1, 0)
  
  #accuracy is the average # of correct classifications
  accuracy <- mean(is_correct)
  return(accuracy)
}


# Check accuracy of the model
#We'll be using AIC for validation and accuracy for measuring performance
log_model_accuracy <- accuracy(data_valid$success, classifications_success)
print(log_model_accuracy)


## I: Simplest Logistic Regression
log_mod_1 <- glm(success~goal, data = data_train, family = "binomial")
summary(log_mod_1) #AIC 9.2k

# Using the validation data to test accuracy of the model
log_preds_1 <- predict(log_mod_1, newdata = data_valid, type = "response")
log_class_1 <- factor(ifelse(log_preds_1 >= 0.445,"YES","NO"))
log_class_1 <- ifelse(is.na(log_class_1), "NO", log_class_1)
print(accuracy(data_valid$success, log_class_1)) #Accuracy = _0.56__%

## II: With most important features only. Minimizing AIC
log_mod_2 <- glm(success~goal+campaign_duration+num_words+grade_level, data = data_train, family = "binomial")
summary(log_mod_2) #AIC 8.9k

# Using the validation data to test accuracy of the model
log_preds_2 <- predict(log_mod_2, newdata = data_valid, type = "response")
log_class_2 <- factor(ifelse(log_preds_2 >= 0.445,"YES","NO"))
print(accuracy(data_valid$success, log_class_2)) #Accuracy = _0.64__%

## III: With intuitive features
log_mod_3 <- glm(success~goal+campaign_duration+num_words+grade_level+state+category_parent+female_project+minage_creator+isLogoPic+contains_youtube, data = data_train, family = "binomial")
summary(log_mod_3) #AIC _8.5k__

# Using the validation data to test accuracy of the model
log_preds_3 <- predict(log_mod_3, newdata = data_train, type = "response")
log_class_3 <- factor(ifelse(log_preds_3 >= 0.45,"YES","NO"))
print(accuracy(data_valid$success, log_class_3)) #Accuracy = _0.667__%


# To create output
# Make predictions for the test data
classifications_success <- predict(log_mod, newdata = data_test, type = "response")
classifications_success <- ifelse(log_preds > 0.445, "YES", "NO")
classifications_success <- ifelse(is.na(classifications_success), "NO", classifications_success)

table(log_class_3, useNA = "always")
#output to a .csv file (just like in class contest!)
write.table(log_class_3, "success_group39.csv", row.names = FALSE, col.names = 'x')

