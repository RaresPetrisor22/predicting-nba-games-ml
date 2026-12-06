import time
from src.features.feature_engineer import build_features
from src.model.backtest import run_backtest, BACKTEST_PATH


def main():
    start = time.time()
    features = build_features("data/nba_games.csv")
    results = run_backtest(features)
    results.to_csv(BACKTEST_PATH, index=False)

    weeks = results["model_trained_on_games_before"].nunique()
    print(f"Backtest: {len(results):,} games predicted by {weeks} weekly models "
          f"({results['date'].min()} to {results['date'].max()}) in {time.time() - start:.0f}s")
    print(f"Saved to {BACKTEST_PATH}")


if __name__ == "__main__":
    main()
