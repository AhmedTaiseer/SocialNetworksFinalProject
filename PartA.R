# Part A:
# install.packages("igraph")
library(igraph)
library(Matrix)

#load data
# edge list ( undirected graph, drop duplicate edges / self-loops )
edges <- read.table("facebook_combined.txt", col.names = c("from", "to"))
g <- simplify(graph_from_data_frame(edges, directed = FALSE))
cat("Nodes:", vcount(g), " Edges:", ecount(g), "\n")   

#graph representations
head(as_edgelist(g))                          # edge list
head(as_adj_list(g)[[1]])                     # adjacency list (neighbors of first node)
A <- as_adjacency_matrix(g, sparse = TRUE)    # adjacency matrix (sparse)
A[1:10, 1:10]
isSymmetric(A)                                # undirected -> symmetric
sum(diag(A))                                  # no self-loops -> 0
all(rowSums(A) == degree(g))                  # row sums = degrees

#degree + average degree
deg <- degree(g)
summary(deg)
mean(deg)                                     # ~43.69
2 * ecount(g) / vcount(g)                     # same number, 2E/N
max(deg); min(deg)
head(sort(deg, decreasing = TRUE), 10)        # biggest hubs
names(which.max(deg))                         

#dd plots (saved to figures)
dd <- degree_distribution(g, cumulative = TRUE)

png("figures/degree_hist.png", width = 900, height = 600)
hist(deg, breaks = 60, main = "Degree distribution",
     xlab = "Degree", ylab = "Number of nodes")
dev.off()

png("figures/degree_loglog.png", width = 900, height = 600)
plot(1:max(deg), dd[-1], log = "xy",
     xlab = "Degree k", ylab = "P(K >= k)", main = "Log-log CCDF")
dev.off()

#4. connectivity
is_connected(g)
components(g)$no                              # N of components
max(components(g)$csize)                      # giant component size
diameter(g)                                   # ~8
mean_distance(g)                              # ~3.69
length(articulation_points(g))                # ~11
#5ly balk vertex and edge connectivity are both 1 (cut vertices exist, min degree = 1),
# so we skip the slow functions and just state that in the report

#special graphs (same size as ours)
n <- vcount(g); m <- ecount(g); k <- round(m / n)
er <- sample_gnm(n, m)                                    # random graph
ba <- sample_pa(n, m = k, directed = FALSE)               # scale-free
ws <- sample_smallworld(1, n, nei = k, p = 0.05)          # small-world

cmp <- function(x, nm) data.frame(
  graph = nm, avg_deg = mean(degree(x)), max_deg = max(degree(x)),
  clustering = transitivity(x), avg_path = mean_distance(x))

tab <- rbind(cmp(g, "Real"), cmp(er, "ER"), cmp(ba, "BA"), cmp(ws, "WS"))
print(tab)
write.csv(tab, "outputs/special_graphs.csv", row.names = FALSE)

#quantifying social structure
edge_density(g)                                           # ~0.0108
transitivity(g, type = "global")                          # ~0.519
mean(transitivity(g, type = "local", isolates = "zero"))  # ~0.606
assortativity_degree(g)                                   # ~0.064

#centrality measures
# betweenness gonna take a min or so fa 5ly balk
cent <- data.frame(
  node        = V(g)$name,
  degree      = degree(g),
  closeness   = closeness(g),
  betweenness = betweenness(g),
  eigenvector = eigen_centrality(g)$vector,
  pagerank    = page_rank(g)$vector,
  clustering  = transitivity(g, type = "local", isolates = "zero")
)

# top 5 nodes for each measure
for (nm in c("degree", "closeness", "betweenness", "pagerank", "eigenvector")) {
  cat("\nTop 5 by", nm, "\n")
  print(head(cent[order(-cent[[nm]]), c("node", nm)], 5))
}

# how much do the measures agree with each other?
round(cor(cent[, 2:6], method = "spearman"), 2)

#community detection + modularity
lv <- cluster_louvain(g)
lp <- cluster_label_prop(g)

res <- data.frame(
  method      = c("Louvain", "LabelProp"),
  communities = c(length(lv), length(lp)),
  modularity  = c(modularity(lv), modularity(lp))
)
print(res)
write.csv(res, "outputs/communities.csv", row.names = FALSE)

sort(sizes(lv), decreasing = TRUE)            # community sizes
cent$community <- membership(lv)              # keep community ID for Part B

#community plot
# the layout is slow awi so compute it only once w its gon take a while go eat something
lay <- layout_with_drl(g)

pal <- rainbow(length(lv), s = 0.7, v = 0.9)
V(g)$color <- pal[membership(lv)]
V(g)$size  <- 2 + 6 * sqrt(degree(g) / max(degree(g)))

png("figures/communities.png", width = 1600, height = 1600, res = 150)
plot(g, layout = lay, vertex.label = NA, vertex.frame.color = NA,
     edge.width = 0.2, edge.color = rgb(0, 0, 0, 0.05))
dev.off()

#save node table + final check
write.csv(cent, "outputs/node_features.csv", row.names = FALSE)
list.files("figures")    # degree_hist, degree_loglog, communities
list.files("outputs")    # special_graphs, communities, node_features
features <- read.csv("outputs/node_features.csv")
dir.create("figures", showWarnings = FALSE)
dir.create("outputs", showWarnings = FALSE)
head(features)
str(features)
summary(features)

setwd("C:/Users/ahmed/Documents/social networks project") #REPLACE WITH UR PROJECT DIRECTORY YA GD3AN
library(igraph)

edges <- read.table("facebook_combined.txt", col.names = c("from", "to"))
g <- simplify(graph_from_data_frame(edges, directed = FALSE))

el <- as_edgelist(g)
write.csv(data.frame(from = el[, 1], to = el[, 2]), "Outputs/edges.csv", row.names = FALSE)
write.csv(data.frame(node = V(g)$name), "Outputs/nodes.csv", row.names = FALSE)



-----------------------------------------------------------

# B2: Prepare link prediction data

set.seed(42)

# Extract existing edges (positive examples)
positive_pairs <- as.data.frame(as_edgelist(g))
colnames(positive_pairs) <- c("from", "to")

# Label existing edges as 1
positive_pairs$label <- 1

# Shuffle and split positive pairs
positive_pairs <- positive_pairs[sample(nrow(positive_pairs)), ]

split_index <- floor(0.8 * nrow(positive_pairs))

train_positive <- positive_pairs[1:split_index, ]
test_positive  <- positive_pairs[(split_index + 1):nrow(positive_pairs), ]

# Check sizes
nrow(train_positive)
nrow(test_positive)


# Generate negative pairs (non-existing edges)

set.seed(42)

target_n <- nrow(positive_pairs)

negative_pairs <- data.frame(
  from = character(),
  to = character()
)

while (nrow(negative_pairs) < target_n) {

  # Generate random node pairs
  u <- sample(V(g)$name, target_n, replace = TRUE)
  v <- sample(V(g)$name, target_n, replace = TRUE)

  candidate <- data.frame(
    from = pmin(u, v),
    to = pmax(u, v)
  )

  # Remove self-pairs
  candidate <- candidate[candidate$from != candidate$to, ]

  # Remove existing edges
  candidate <- candidate[
    !apply(candidate, 1, function(x)
      are_adjacent(g, x[1], x[2])),
  ]

  # Combine and remove duplicates
  negative_pairs <- unique(rbind(negative_pairs, candidate))
}

negative_pairs <- head(negative_pairs, target_n)

negative_pairs$label <- 0
# Generate negative pairs (non-existing edges)

set.seed(42)

target_n <- nrow(positive_pairs)

negative_pairs <- data.frame(
  from = character(),
  to = character()
)

while (nrow(negative_pairs) < target_n) {
  
  # Generate random candidate edges
  candidate_graph <- sample_gnm(
    vcount(g),
    as.integer(ceiling(target_n * 1.1)),
    directed = FALSE,
    loops = FALSE
  )
  
  candidate <- as.data.frame(as_edgelist(candidate_graph))
  colnames(candidate) <- c("from", "to")
  
  # Convert candidate vertex indexes to original node IDs
  candidate$from <- V(g)$name[as.integer(candidate$from)]
  candidate$to <- V(g)$name[as.integer(candidate$to)]
  
  # Remove existing edges
  candidate <- candidate[
    !apply(candidate, 1, function(x)
      are_adjacent(g, x[1], x[2])),
  ]
  
  # Standardize pair order
  candidate$from <- pmin(candidate$from, candidate$to)
  candidate$to <- pmax(candidate$from, candidate$to)
  
  # Combine and remove duplicates
  negative_pairs <- unique(rbind(negative_pairs, candidate))
}

negative_pairs <- head(negative_pairs, target_n)
negative_pairs$label <- 0

nrow(negative_pairs)
# Shuffle negative pairs
negative_pairs <- negative_pairs[sample(nrow(negative_pairs)), ]

# Split 80/20
train_negative <- negative_pairs[1:split_index, ]
test_negative <- negative_pairs[(split_index + 1):nrow(negative_pairs), ]

# Combine positive and negative pairs
train_data <- rbind(train_positive, train_negative)
test_data <- rbind(test_positive, test_negative)

# Shuffle datasets
train_data <- train_data[sample(nrow(train_data)), ]
test_data <- test_data[sample(nrow(test_data)), ]

# Check class balance
table(train_data$label)
table(test_data$label)
# Use training positive edges only
train_graph <- graph_from_data_frame(
  train_positive[, c("from", "to")],
  directed = FALSE,
  vertices = data.frame(name = V(g)$name)
)

train_graph <- simplify(train_graph)

vcount(train_graph)
ecount(train_graph)
get_pair_features <- function(net, u, v, remove_edge = FALSE) {
  
  neighbors_u <- as_ids(neighbors(net, u))
  neighbors_v <- as_ids(neighbors(net, v))
  
  if (remove_edge) {
    neighbors_u <- setdiff(neighbors_u, v)
    neighbors_v <- setdiff(neighbors_v, u)
  }
  
  common <- intersect(neighbors_u, neighbors_v)
  union_size <- length(union(neighbors_u, neighbors_v))
  
  cn <- length(common)
  jac <- if (union_size == 0) 0 else cn / union_size
  
  common_degrees <- degree(net, common)
  
  aa <- if (length(common) == 0) {
    0
  } else {
    sum(1 / log(common_degrees[common_degrees > 1]))
  }
  
  deg_u <- degree(net, u)
  deg_v <- degree(net, v)
  
  if (remove_edge) {
    deg_u <- deg_u - 1
    deg_v <- deg_v - 1
  }
  
  pa <- deg_u * deg_v
  
  return(c(
    common_neighbors = cn,
    jaccard = jac,
    adamic_adar = aa,
    preferential_attachment = pa
  ))
}
# Training features
train_features <- t(mapply(
  function(u, v, label)
    get_pair_features(train_graph, u, v, remove_edge = (label == 1)),
  train_data$from,
  train_data$to,
  train_data$label
))

train_features <- as.data.frame(train_features)

# Testing features
test_features <- t(mapply(
  function(u, v)
    get_pair_features(train_graph, u, v),
  test_data$from,
  test_data$to
))

test_features <- as.data.frame(test_features)
# Convert to data frames
train_features <- as.data.frame(train_features)
test_features <- as.data.frame(test_features)

# Fix column names
colnames(train_features) <- c(
  "common_neighbors",
  "jaccard",
  "adamic_adar",
  "preferential_attachment"
)

colnames(test_features) <- c(
  "common_neighbors",
  "jaccard",
  "adamic_adar",
  "preferential_attachment"
)

# Remove unnecessary row names
rownames(train_features) <- NULL
rownames(test_features) <- NULL

train_features$label <- train_data$label
test_features$label <- test_data$label


# Add target labels
train_features$label <- train_data$label
test_features$label <- test_data$label
# Add target labels
train_features$label <- train_data$label
test_features$label <- test_data$label
# Check dimensions
dim(train_features)
dim(test_features)

# Check class balance
table(train_features$label)
table(test_features$label)

# Check missing values
colSums(is.na(train_features))
colSums(is.na(test_features))

# Inspect results
head(train_features)

summary(train_features)


library(randomForest)
library(xgboost)
install.packages("plyr") #pROC dependency
install.packages("pROC")
library(pROC)

set.seed(42)

train_features$label <- factor(train_features$label, levels = c(0, 1))
test_features$label  <- factor(test_features$label,  levels = c(0, 1))

# Preferential attachment and common neighbors are very right-skewed,
# so for the linear model we log-transform them
prep <- function(d) {
  d$common_neighbors <- log1p(d$common_neighbors)
  d$preferential_attachment <- log1p(d$preferential_attachment)
  d
}
tr_lin <- prep(train_features)
te_lin <- prep(test_features)

# helper: metrics 
evaluate <- function(name, prob, truth, thr = 0.5) {
  pred <- ifelse(prob >= thr, 1, 0)
  truth <- as.numeric(as.character(truth))
  tp <- sum(pred == 1 & truth == 1); fp <- sum(pred == 1 & truth == 0)
  fn <- sum(pred == 0 & truth == 1)
  prec <- tp / (tp + fp); rec <- tp / (tp + fn)
  data.frame(model = name,
             AUC = as.numeric(auc(roc(truth, prob, quiet = TRUE))),
             accuracy = mean(pred == truth),
             precision = prec, recall = rec,
             F1 = 2 * prec * rec / (prec + rec))
}

# Model 1: Logistic Regression
lr <- glm(label ~ ., data = tr_lin, family = binomial)
summary(lr)                                   # coefficients = interpretability
round(exp(coef(lr)), 3)                       # odds ratios
p_lr <- predict(lr, te_lin, type = "response")

# Model 2: Random Forest 
rf <- randomForest(label ~ ., data = train_features, ntree = 500, importance = TRUE)
importance(rf)
varImpPlot(rf)
p_rf <- predict(rf, test_features, type = "prob")[, "1"]

# Model 3: Gradient Boosting (XGBoost)
xtr <- as.matrix(train_features[, 1:4]); ytr <- as.numeric(as.character(train_features$label))
xte <- as.matrix(test_features[, 1:4])
xgb <- xgboost(data = xtr, label = ytr, nrounds = 200, max_depth = 3, eta = 0.1,
               objective = "binary:logistic", verbose = 0)
p_xgb <- predict(xgb, xte)

#Compare on the test set
results <- rbind(
  evaluate("Logistic Regression", p_lr,  test_features$label),
  evaluate("Random Forest",       p_rf,  test_features$label),
  evaluate("XGBoost",             p_xgb, test_features$label)
)
print(results)
write.csv(results, "outputs/model_comparison.csv", row.names = FALSE)

# ROC curves
png("figures/roc_models.png", width = 900, height = 700)
y <- as.numeric(as.character(test_features$label))
plot(roc(y, p_lr, quiet = TRUE), col = "blue", main = "ROC: link prediction")
plot(roc(y, p_rf, quiet = TRUE), col = "darkgreen", add = TRUE)
plot(roc(y, p_xgb, quiet = TRUE), col = "red", add = TRUE)
legend("bottomright", c("Logistic", "Random Forest", "XGBoost"),
       col = c("blue", "darkgreen", "red"), lwd = 2)
dev.off()

summary(lr)

