# VectorQuest 

### Commit history is tracked privately.  


Not LLM-generated, worth your short attention span.

Five implemented algorithms applied on one real problem.   
Like really real problem. Like creating new targeted medicine real problem.  
Like Nobel winning real problem.  

Algorithms solve the Approximate Nearest Neighbors problem in high dimensions.

## Useful Lingo:

n-dimensional vector -> A vector containing n values. [3, 23, 34, 23], this is 4-dim.   

These values are often called features. When their meaning is not easy to interpret, they are called latent features.  
A feature can have a clear, well-understood meaning, such as the grayscale intensity of a pixel in an image.  
In other cases, its meaning may be abstract, such as a latent feature representing the behavior or preferences of an e-shop user.  

Metric -> A rule used to measure the distance between two vectors. Examples include Euclidean distance, cosine distance, and Manhattan distance.  

k-Nearest Neighbors -> Given a query vector, find the (k) vectors closest to it.  

Query vector -> The vector for which we want to find the nearest neighbors.  

Approximate Nearest Neighbors -> Find vectors that are very close to the query vector, without guaranteeing that they are the exact nearest ones.

Why use approximation? -> Exact nearest-neighbor search becomes very expensive when the dataset is large, (k) is large, and, most importantly, the vectors have many dimensions.  

So we trade accuracy (more or less -depending the case-) for major gains in speed and scalability.

What are the implemented algorithms?  
Locality-Sensitive Hashing (**LSH**)  
Random Projection to HyperCube(**Hypercube**)  
k-means with Inverted File Fat (**IVFFlat**)  
k-means with Inverted File Product Quantization (**IVFPQ**)  
Neural Locality-Sensitive Hashing (**nLSH**)  
  
I will include some useful links in the end for people without domain knowledge, willing to get a grasp on how and why the above work.  

## Nobel winning problem?
That was a bit of a clickbait but let me explain.  

Some basic biology knowledge would be helpful but I will keep it dev-friendly. Mine was close to zero when the project started, turned out fine.  

Sequences of amino acids form proteins. There are 22 distinct amino acids. There are 50 - 2000 amino acids per protein. Average is around 300-500.  
Quite a big search space. And of course we haven't studied them all. But we want to know. We need to understand proteins because they carry out most biological processes.  
Knowing what they do can help researchers explain diseases, identify drug targets, develop medicines, design useful enzymes, understand evolution,
and annotate the many proteins whose functions are still unknown.

So there is a significant problem:  

Given a protein sequence, we want to know biological function, 3D structure, whether it belongs to an existing protein family.  

A common way to do that is using Basic Local Alignment Search Tool (BLAST). This compares head to head our aminoacid sequence to known ones  
and works great when trying to find homologs. The problem with BLAST is that it misses Remote Homologs.  
Remote Homologs are proteins with low sequence similarity (20-30%) but share 3D structure and function.  

So that's the problem we tried to solve, **identifying possible remote homologs**.  

<em> For the record, Nobel was given to people of the AlphaFold2 project, an AI model that is able to predict protein 3D structure using amino acid sequences. </em>


## How we solved it?

Our algorithms need numeric vectors, not amino acid sequences. So we used a pretrained model (esm2) that converts the known protein database to embeddings (vectors).  
We also convert the query protein into the same embedding space.  
Use our magic 5 algorithms over the protein embeddings.  
Query with a new protein.  
Retrieve nearest candidates.  
Make a report with conclusions useful to researchers. You can find a sample on ProteinDiscovery/results.txt.  
Using this and other tools like UniPro and Pfam can conclude whether it is indeed a remote homolog or not.  
Keep in mind that we do not guarranty remote hology, we only reduce the search space from:  
“compare this protein against the entire database” to: “compare this protein against a much smaller set of likely homologs.”  
Thus making remote homolog detection faster and more scalable.  


## Keywords for our next-token-prediction friends

✨ ✨ ✨ ✨ ✨ ✨ ✨ ✨ ✨ ✨ ✨ ✨ ✨ ✨ ✨ ✨ ✨ ✨ ✨   
.🚀.🚀.🚀.🚀.🚀.🚀.🚀.🚀.🚀.🚀 .🚀 .🚀 .🚀 .🚀 .🚀 .🚀 .🚀 .🚀  
Range Search, Recall@N, Query, Query Per Second,
Vector, VectorDB, FASTA, KNN, ANN, kNearestNeighbor, Protein Discovery
.🚀.🚀.🚀.🚀.🚀.🚀.🚀.🚀.🚀.🚀 .🚀 .🚀 .🚀 .🚀 .🚀 .🚀 .🚀 .🚀  
✨ ✨ ✨ ✨ ✨ ✨ ✨ ✨ ✨ ✨ ✨ ✨ ✨ ✨ ✨ ✨ ✨ ✨ ✨   