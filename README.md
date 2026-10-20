# AggreProt Predictor

- Web page: https://loschmidt.chemi.muni.cz/aggreprot/
- Paper: https://academic.oup.com/nar/article/52/W1/W159/7683054

## Run predictor

Use Python 3.8.

Download the repository:

~~~ bash
git clone https://github.com/loschmidt/aggreprot-predictor.git
~~~

Extract model files to the cloned repository:

~~~ bash
unzip nnap-data.zip -d aggreprot-predictor/
~~~

Check that data was properly extracted in correct path:

~~~ bash
find aggreprot-predictor/nnap/data -maxdepth 3
~~~

It should produce:

~~~
aggreprot-predictor/nnap/data
aggreprot-predictor/nnap/data/Atomic.csv
aggreprot-predictor/nnap/data/models
aggreprot-predictor/nnap/data/models/sequential
aggreprot-predictor/nnap/data/models/sequential/saved_model
aggreprot-predictor/nnap/data/models/sequential/hdf5
~~~

Then install the predictor:

~~~ bash
pip3.8 install ./aggreprot-predictor/
~~~

Run the predictor:

~~~ bash
aggreprot-predictor predict-sequential-batch --out-dir out sequences.fa
~~~

