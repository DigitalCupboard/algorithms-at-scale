window.SYNTHESES = {
  "generated": "2026-12-08",
  "model": "read for this build",
  "method": "Every finding on this page was written from a paper opened for this build and read beyond its abstract. The papers were read as arXiv preprints, through an automatic summary of their full text and not the text itself, so check an exact number against the paper before you reuse it. Papers marked \"read in part\" yielded only their abstract and introduction. The other papers in each category were not read; they are listed in the Explorer.",
  "categories": [
    {
      "id": "storage_memory",
      "name": "Data storage and memory management",
      "nPapers": 1,
      "nFindings": 2,
      "status": "ok",
      "overview": "Problems involving storing massive amounts of data efficiently. The findings below come from 1 of the 26 papers in this category.",
      "points": [
        {
          "point": "On synthetic data, Roaring bitmaps used about half the space of Concise and a quarter of WAH on sparse bitmaps, and intersected roughly four to five times faster than both.",
          "papers": [
            {
              "title": "Better bitmap performance with Roaring bitmaps",
              "year": 2015,
              "url": "https://doi.org/10.1002/spe.2325",
              "key": "doi:10.1002/spe.2325",
              "read": "read in full · arXiv preprint 1402.6407"
            }
          ]
        },
        {
          "point": "On a very sparse real dataset (Census2000), Roaring needed about four times the memory of Concise while still intersecting about four times faster.",
          "papers": [
            {
              "title": "Better bitmap performance with Roaring bitmaps",
              "year": 2015,
              "url": "https://doi.org/10.1002/spe.2325",
              "key": "doi:10.1002/spe.2325",
              "read": "read in full · arXiv preprint 1402.6407"
            }
          ]
        }
      ]
    },
    {
      "id": "search_retrieval",
      "name": "Data searching and retrieval",
      "nPapers": 1,
      "nFindings": 2,
      "status": "ok",
      "overview": "Finding specific information in massive datasets quickly. The findings below come from 1 of the 27 papers in this category.",
      "points": [
        {
          "point": "On read-only integer datasets, learned indexes were 1.5 to 3 times faster than a read-optimised B-tree and up to two orders of magnitude smaller.",
          "papers": [
            {
              "title": "The Case for Learned Index Structures",
              "year": 2018,
              "url": "https://doi.org/10.1145/3183713.3196909",
              "key": "doi:10.1145/3183713.3196909",
              "read": "read in full · arXiv preprint 1712.01208"
            }
          ]
        },
        {
          "point": "The gains are reported for read-only analytical workloads; the authors leave write-heavy workloads as an open challenge.",
          "papers": [
            {
              "title": "The Case for Learned Index Structures",
              "year": 2018,
              "url": "https://doi.org/10.1145/3183713.3196909",
              "key": "doi:10.1145/3183713.3196909",
              "read": "read in full · arXiv preprint 1712.01208"
            }
          ]
        }
      ]
    },
    {
      "id": "aggregation_analytics",
      "name": "Data aggregation and analytics",
      "nPapers": 1,
      "nFindings": 2,
      "status": "ok",
      "overview": "Computing statistics and summaries over enormous datasets. The findings below come from 1 of the 33 papers in this category.",
      "points": [
        {
          "point": "The KLL sketch answers all quantile queries within additive rank error εn using O((1/ε)·log log(1/δ)) space for failure probability δ, and the paper proves a matching lower bound.",
          "papers": [
            {
              "title": "Optimal Quantile Approximation in Streams",
              "year": 2016,
              "url": "https://doi.org/10.1109/focs.2016.17",
              "key": "doi:10.1109/focs.2016.17",
              "read": "read in full · arXiv preprint 1603.05346"
            }
          ]
        },
        {
          "point": "That optimal-space version is not mergeable, because part of it is a Greenwald-Khanna summary; the fully mergeable variant needs O((1/ε)·log² log(1/δ)) space.",
          "papers": [
            {
              "title": "Optimal Quantile Approximation in Streams",
              "year": 2016,
              "url": "https://doi.org/10.1109/focs.2016.17",
              "key": "doi:10.1109/focs.2016.17",
              "read": "read in full · arXiv preprint 1603.05346"
            }
          ]
        }
      ]
    },
    {
      "id": "streaming",
      "name": "Data streaming and real-time processing",
      "nPapers": 1,
      "nFindings": 2,
      "status": "ok",
      "overview": "Processing data continuously without storing everything in memory. The findings below come from 1 of the 32 papers in this category.",
      "points": [
        {
          "point": "DDSketch gives a relative-error guarantee on quantile values instead of a rank-error one: with accuracy parameter α = 0.01 its estimates stayed within 1% of the true value on all three test datasets.",
          "papers": [
            {
              "title": "DDSketch: a fast and fully-mergeable quantile sketch with relative-error guarantees",
              "year": 2019,
              "url": "https://doi.org/10.14778/3352063.3352135",
              "key": "doi:10.14778/3352063.3352135",
              "read": "read in full · arXiv preprint 1908.10693"
            }
          ]
        },
        {
          "point": "Two sketches merge by adding bucket counts, so the sketch is fully mergeable. If the number of buckets is capped, collapsing the smallest buckets can void the guarantee for low quantiles; the authors report the cap was never reached in their experiments.",
          "papers": [
            {
              "title": "DDSketch: a fast and fully-mergeable quantile sketch with relative-error guarantees",
              "year": 2019,
              "url": "https://doi.org/10.14778/3352063.3352135",
              "key": "doi:10.14778/3352063.3352135",
              "read": "read in full · arXiv preprint 1908.10693"
            }
          ]
        }
      ]
    },
    {
      "id": "distributed",
      "name": "Distributed data processing",
      "nPapers": 2,
      "nFindings": 3,
      "status": "ok",
      "overview": "Processing massive datasets across multiple machines. The findings below come from 2 of the 36 papers in this category.",
      "points": [
        {
          "point": "Consistent hashing with bounded loads caps every server at ⌈c·m/n⌉ items for m items, n servers and a chosen c = 1+ε; for 1 < c ≤ 2 the expected number of items moved per insertion or deletion is O(1/ε²).",
          "papers": [
            {
              "title": "Consistent Hashing with Bounded Loads",
              "year": 2018,
              "url": "https://doi.org/10.1137/1.9781611975031.39",
              "key": "doi:10.1137/1.9781611975031.39",
              "read": "read in full · arXiv preprint 1608.01350"
            }
          ]
        },
        {
          "point": "Paxos and Raft differ mainly in leader election: Raft only elects a server whose log is already up to date, while Paxos lets any server win and then brings its log up to date.",
          "papers": [
            {
              "title": "Paxos vs Raft: have we reached consensus on distributed consensus?",
              "year": 2020,
              "url": "https://doi.org/10.1145/3380787.3393681",
              "key": "doi:10.1145/3380787.3393681",
              "read": "read in full · arXiv preprint 2004.05074"
            }
          ]
        },
        {
          "point": "The authors find Raft only slightly more understandable than Paxos, and credit the difference mostly to its presentation, not to the algorithm.",
          "papers": [
            {
              "title": "Paxos vs Raft: have we reached consensus on distributed consensus?",
              "year": 2020,
              "url": "https://doi.org/10.1145/3380787.3393681",
              "key": "doi:10.1145/3380787.3393681",
              "read": "read in full · arXiv preprint 2004.05074"
            }
          ]
        }
      ]
    },
    {
      "id": "graph",
      "name": "Graph processing and network analytics",
      "nPapers": 2,
      "nFindings": 4,
      "status": "ok",
      "overview": "Processing massive interconnected datasets such as social networks, transportation networks, and communication networks. The findings below come from 2 of the 29 papers in this category.",
      "points": [
        {
          "point": "The Louvain method partitioned a web graph of 118 million nodes and about one billion links in roughly 152 minutes.",
          "papers": [
            {
              "title": "Fast unfolding of communities in large networks",
              "year": 2008,
              "url": "https://doi.org/10.1088/1742-5468/2008/10/p10008",
              "key": "doi:10.1088/1742-5468/2008/10/p10008",
              "read": "read in full · arXiv preprint 0803.0476"
            }
          ]
        },
        {
          "point": "On a 325,000-node web network it reached slightly higher modularity than the Clauset-Newman-Moore method in about 3 seconds, against about 5,000 seconds.",
          "papers": [
            {
              "title": "Fast unfolding of communities in large networks",
              "year": 2008,
              "url": "https://doi.org/10.1088/1742-5468/2008/10/p10008",
              "key": "doi:10.1088/1742-5468/2008/10/p10008",
              "read": "read in full · arXiv preprint 0803.0476"
            }
          ]
        },
        {
          "point": "Louvain can return badly connected or even disconnected communities: in the paper's tests up to a quarter of communities were badly connected, and running the algorithm repeatedly made this worse.",
          "papers": [
            {
              "title": "From Louvain to Leiden: guaranteeing well-connected communities",
              "year": 2019,
              "url": "https://doi.org/10.1038/s41598-019-41695-z",
              "key": "doi:10.1038/s41598-019-41695-z",
              "read": "read in full · arXiv preprint 1810.08473"
            }
          ]
        },
        {
          "point": "The Leiden algorithm guarantees connected communities, and its first iteration ran about 2 to 20 times faster than Louvain's on the empirical networks tested.",
          "papers": [
            {
              "title": "From Louvain to Leiden: guaranteeing well-connected communities",
              "year": 2019,
              "url": "https://doi.org/10.1038/s41598-019-41695-z",
              "key": "doi:10.1038/s41598-019-41695-z",
              "read": "read in full · arXiv preprint 1810.08473"
            }
          ]
        }
      ]
    },
    {
      "id": "compression_transmission",
      "name": "Data compression and transmission",
      "nPapers": 1,
      "nFindings": 1,
      "status": "ok",
      "overview": "Reducing the storage and communication cost of massive datasets. The findings below come from 1 of the 28 papers in this category.",
      "points": [
        {
          "point": "The vectorised scheme SIMD-BP128 is reported to decode about twice as fast as varint-G8IU and PFOR while saving up to 2 bits per integer, reaching about 2.3 billion integers per second on a 3.4 GHz Core i7.",
          "papers": [
            {
              "title": "Decoding billions of integers per second through vectorization",
              "year": 2013,
              "url": "https://doi.org/10.1002/spe.2203",
              "key": "doi:10.1002/spe.2203",
              "read": "read in part · arXiv preprint 1209.2137"
            }
          ]
        }
      ]
    },
    {
      "id": "security_integrity",
      "name": "Data security and integrity",
      "nPapers": 1,
      "nFindings": 2,
      "status": "ok",
      "overview": "Algorithms and data structures that improve the reliability and integrity of massive data systems. The findings below come from 1 of the 22 papers in this category.",
      "points": [
        {
          "point": "With n = 3f+1 replicas, HotStuff needs a number of authenticators linear in n for a correct leader to drive a decision, including when the leader is replaced; PBFT's view change is cubic.",
          "papers": [
            {
              "title": "HotStuff: BFT Consensus with Linearity and Responsiveness",
              "year": 2019,
              "url": "https://doi.org/10.1145/3293611.3331591",
              "key": "doi:10.1145/3293611.3331591",
              "read": "read in full · arXiv preprint 1803.05069 (an earlier version, titled 'HotStuff: BFT Consensus in the Lens of Blockchain')"
            }
          ]
        },
        {
          "point": "The protocol is optimistically responsive: once the network is synchronous a correct leader proceeds on the first n−f responses. The authors accept one extra phase of latency for these properties.",
          "papers": [
            {
              "title": "HotStuff: BFT Consensus with Linearity and Responsiveness",
              "year": 2019,
              "url": "https://doi.org/10.1145/3293611.3331591",
              "key": "doi:10.1145/3293611.3331591",
              "read": "read in full · arXiv preprint 1803.05069 (an earlier version, titled 'HotStuff: BFT Consensus in the Lens of Blockchain')"
            }
          ]
        }
      ]
    },
    {
      "id": "ml_data",
      "name": "Machine learning and AI data processing",
      "nPapers": 4,
      "nFindings": 7,
      "status": "ok",
      "overview": "Handling massive datasets used for training and inference. The findings below come from 4 of the 33 papers in this category.",
      "points": [
        {
          "point": "The authors argue that HNSW search cost scales logarithmically with dataset size under an idealised graph assumption, and confirm it empirically only on low-dimensional data.",
          "papers": [
            {
              "title": "Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs",
              "year": 2020,
              "url": "https://doi.org/10.1109/tpami.2018.2889473",
              "key": "doi:10.1109/tpami.2018.2889473",
              "read": "read in full · arXiv preprint 1603.09320"
            }
          ]
        },
        {
          "point": "On the SIFT, GloVe, DEEP and CoPhIR benchmarks HNSW outperformed NSW, FLANN, Annoy, VP-tree and FALCONN.",
          "papers": [
            {
              "title": "Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs",
              "year": 2020,
              "url": "https://doi.org/10.1109/tpami.2018.2889473",
              "key": "doi:10.1109/tpami.2018.2889473",
              "read": "read in full · arXiv preprint 1603.09320"
            }
          ]
        },
        {
          "point": "The paper reports a nearest-neighbour implementation 8.5 times faster than the previous GPU state of the art, and a k-nearest-neighbour graph over one billion vectors built in under 12 hours on four Titan X GPUs.",
          "papers": [
            {
              "title": "Billion-Scale Similarity Search with GPUs",
              "year": 2021,
              "url": "https://doi.org/10.1109/tbdata.2019.2921572",
              "key": "doi:10.1109/tbdata.2019.2921572",
              "read": "read in part · arXiv preprint 1702.08734"
            }
          ]
        },
        {
          "point": "XGBoost's sparsity-aware split finding ran about 50 times faster than a naive implementation on a sparse, one-hot-encoded dataset, and cache-aware prefetching roughly doubled the speed of exact greedy search at 10 million instances.",
          "papers": [
            {
              "title": "XGBoost: A Scalable Tree Boosting System",
              "year": 2016,
              "url": "https://doi.org/10.1145/2939672.2939785",
              "key": "doi:10.1145/2939672.2939785",
              "read": "read in full · arXiv preprint 1603.02754"
            }
          ]
        },
        {
          "point": "Exact greedy split search is not efficient once data exceeds memory, which is why the system adds an approximate algorithm built on a weighted quantile sketch.",
          "papers": [
            {
              "title": "XGBoost: A Scalable Tree Boosting System",
              "year": 2016,
              "url": "https://doi.org/10.1145/2939672.2939785",
              "key": "doi:10.1145/2939672.2939785",
              "read": "read in full · arXiv preprint 1603.02754"
            }
          ]
        },
        {
          "point": "Randomised SVD reduces a dense m×n matrix to rank k in O(mn log k) operations with structured random test matrices, against O(mnk) for classical methods, and needs only a constant number of passes over data that does not fit in fast memory.",
          "papers": [
            {
              "title": "Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions",
              "year": 2011,
              "url": "https://doi.org/10.1137/090771806",
              "key": "doi:10.1137/090771806",
              "read": "read in full · arXiv preprint 0909.4061"
            }
          ]
        },
        {
          "point": "The basic scheme loses accuracy when singular values decay slowly; the paper's remedy is a few power iterations, and an oversampling of about five extra columns is usually enough.",
          "papers": [
            {
              "title": "Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions",
              "year": 2011,
              "url": "https://doi.org/10.1137/090771806",
              "key": "doi:10.1137/090771806",
              "read": "read in full · arXiv preprint 0909.4061"
            }
          ]
        }
      ]
    },
    {
      "id": "time_series",
      "name": "Time-series and temporal data processing",
      "nPapers": 2,
      "nFindings": 3,
      "status": "ok",
      "overview": "Processing enormous volumes of timestamped data. The findings below come from 2 of the 32 papers in this category.",
      "points": [
        {
          "point": "PELT finds the exact minimum of the penalised cost, and under the paper's assumptions on segment lengths and the penalty its expected cost is linear in the length of the series, against quadratic without pruning.",
          "papers": [
            {
              "title": "Optimal Detection of Changepoints With a Linear Computational Cost",
              "year": 2012,
              "url": "https://doi.org/10.1080/01621459.2012.737745",
              "key": "doi:10.1080/01621459.2012.737745",
              "read": "read in full · arXiv preprint 1101.1438"
            }
          ]
        },
        {
          "point": "In the paper's simulations PELT segmented more accurately than binary segmentation, though the authors note binary segmentation was still quicker on the examples they considered.",
          "papers": [
            {
              "title": "Optimal Detection of Changepoints With a Linear Computational Cost",
              "year": 2012,
              "url": "https://doi.org/10.1080/01621459.2012.737745",
              "key": "doi:10.1080/01621459.2012.737745",
              "read": "read in full · arXiv preprint 1101.1438"
            }
          ]
        },
        {
          "point": "For a signal with exactly k non-zero Fourier coefficients the sparse Fourier transform runs in O(k log n) time, and for general signals in O(k log n log(n/k)); both beat the FFT when k is small relative to n.",
          "papers": [
            {
              "title": "Nearly optimal sparse fourier transform",
              "year": 2012,
              "url": "https://doi.org/10.1145/2213977.2214029",
              "key": "doi:10.1145/2213977.2214029",
              "read": "read in full · arXiv preprint 1201.2501"
            }
          ]
        }
      ]
    }
  ]
};
