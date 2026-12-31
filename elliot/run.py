"""
Entry point of Elliot: runs the experiment a configuration file describes.
"""

import time
from typing import List, Optional

from elliot import __version__
from elliot.dataset import DataSetLoader, Splitter
from elliot.evaluation import Evaluator
from elliot.evaluation.protocol import prepare_protocols
from elliot.hyperoptimization import evaluate, run_fold
from elliot.namespace import build_namespace
from elliot.recommender.external import RecommendationFile
from elliot.result_handler import ResultHandler, evaluation_report
from elliot.utils import logging
from elliot.utils import wandb_logger
from elliot.utils.callback import CallbackManager
from elliot.utils.device import configure_device
from elliot.utils.enums import DataLoadingStrategy
from elliot.utils.registry import callback_registry

BANNER = u'''

  /\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\   /\\\\\\\\\\\\      /\\\\\\\\\\\\                         ''' + f'Version: {__version__}' + '''                              
  \\/\\\\\\///////////   \\////\\\\\\     \\////\\\\\\                                           
   \\/\\\\\\                 \\/\\\\\\        \\/\\\\\\      /\\\\\\                     /\\\\\\       
    \\/\\\\\\\\\\\\\\\\\\\\\\         \\/\\\\\\        \\/\\\\\\     \\///       /\\\\\\\\\\      /\\\\\\\\\\\\\\\\\\\\\\     
     \\/\\\\\\///////          \\/\\\\\\        \\/\\\\\\      /\\\\\\    /\\\\\\///\\\\\\   \\////\\\\\\////     
      \\/\\\\\\                 \\/\\\\\\        \\/\\\\\\     \\/\\\\\\   /\\\\\\  \\//\\\\\\     \\/\\\\\\    
       \\/\\\\\\                 \\/\\\\\\        \\/\\\\\\     \\/\\\\\\  \\//\\\\\\  /\\\\\\      \\/\\\\\\ /\\\\   
        \\/\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\   /\\\\\\\\\\\\\\\\\\   /\\\\\\\\\\\\\\\\\\  \\/\\\\\\   \\///\\\\\\\\\\/       \\//\\\\\\\\\\  
         \\///////////////   \\/////////   \\/////////   \\///      \\/////          \\/////    
         '''


def run_experiment(config_path: str = "", config_overrides: Optional[List[str]] = None):
    """Run the experiment described by a configuration file: load and split the data,
    train and evaluate every configured model on every test fold, write the results.

    Args:
        config_path (str): Path of the configuration file.
        config_overrides (List[str], optional): Overrides of configuration fields
            (e.g. `experiment.evaluation.cutoffs=[10,20]`;
            `+experiment.<field>=...` adds a field the file does not set).
    """
    print(BANNER)
    logging.init()  # Defaults, until the configuration is read
    logger = logging.get_logger("__main__")

    config = build_namespace(config_path, config_overrides)
    logging.init(config.logging, verbose=config.verbose)
    device = configure_device(config.device)
    
    logger.info("Torch device selected", extra={"context": {"device": str(device)}})

    callbacks = CallbackManager(callbacks=callback_registry.get_all())

    with wandb_logger.tracking(config, config_path):
        logger.info("Start experiment")

        # Data: load and filter, split into folds, prepare their evaluation protocols
        loader = DataSetLoader.from_config(config)
        loader.expect_models(config.models)
        
        callbacks.trigger(
            event_name="on_data_loading_and_filtering", 
            data=loader.dataframe
        )
        
        # A single dataset is split here; `fixed` and `hierarchy` data come split
        splits = None
        if config.data_config.strategy == DataLoadingStrategy.DATASET:
            splits = Splitter(
                loader.dataframe,
                config.splitting,
                seed=config.random_seed,
                has_real_timestamps=loader.has_real_timestamps
            ).process_splitting()
        
        val_data, main_data = loader.build(splits)
        
        callbacks.trigger(
            event_name="on_dataset_creation", 
            val_dataset=val_data,
            main_dataset=main_data
        )
        
        prepare_protocols(config, val_data, main_data)

        # Evaluation: a single evaluator, with the experiment's metrics, for every model
        # (validation and test) and every file of recommendations computed elsewhere
        evaluator = Evaluator(config.evaluation)

        external_recs = config.external_recs
        if external_recs and len(main_data) > 1:
            raise ValueError("Recommendations computed elsewhere (`external_recs`) "
                             "were computed on a single split: they need a single test fold.")

        res_handler = ResultHandler(config.output, evaluator, config.results)

        for model_name, model_config in config.models.items():
            callbacks.trigger(
                event_name="on_model_start", 
                model_name=model_name, 
                model_config=model_config
            )
            
            logging.prepare_logger(model_name)
            
            fold_results, fold_trials = [], []

            # Every test fold, with its validation folds: train (tuning the hyperparameters
            # on the validation folds, if the model has a search space), then test
            for test_fold_index, (val, main) in enumerate(zip(val_data, main_data)):
                logger.info(f"Training begun for {model_name} on test fold {test_fold_index + 1}")
                
                outcome = run_fold(val, main, config, model_config, model_name, test_fold_index, evaluator)
                
                callbacks.trigger(
                    event_name="on_training_complete", 
                    model=outcome.model, 
                    results=outcome.results
                )

                logger.info(f"Evaluation begun for {model_name} on test fold {test_fold_index + 1}")
                
                # The best configuration tested (its variants too), its recommendations
                # written if it saves them
                eval_results = evaluate(outcome.model, main, evaluator, config.output)
                
                callbacks.trigger(
                    event_name="on_evaluation_complete", 
                    model=outcome.model, 
                    results=eval_results
                )

                results = {**outcome.results, **eval_results}
                fold_results.append(results)
                
                if outcome.trials is not None:
                    fold_trials.append(outcome.all_trial_results)

                logger.info(f"Loss:\t{results['loss']}")
                logger.info(f"Best Model params:\t{results['params']}")
                logger.info(f"Best Model results:\t{results['test_results']}")

            callbacks.trigger(
                event_name="on_model_complete", 
                model_name=model_name, 
                results=fold_results, 
                trials=fold_trials
            )

            # The best test fold represents the model
            best_fold = res_handler.add_model(model_name, fold_results, fold_trials)
            
            wandb_logger.collect_best_model_result(model_name, fold_results[best_fold], best_fold + 1)
            
            loader.release_side_information(model_name)

        # Recommendations computed elsewhere: scored on the test fold as the models are
        if external_recs:
            for entry in external_recs:
                for recs in RecommendationFile.from_config(entry, main_data[0]):
                    tic = time.perf_counter()
                    _, results = evaluator.score(recs, main_data[0])
                    name = recs.name
                    
                    # Recommendations a model wrote (`meta.save_recs`) are named as it is
                    if name in res_handler.results:
                        logger.warning(f"External recommendations named as a model, {name}: "
                                       f"reported as {name}-external")
                        name = f"{name}-external"
                    
                    # Nothing is trained: no loss
                    report = {
                        **evaluation_report(name, {"path": recs.path, "id_space": recs.id_space}, results),
                        "loss": None,
                        "time": time.perf_counter() - tic
                    }
                    
                    logger.info(f"External recommendations {report['name']} results:\t{report['test_results']}")
                    
                    res_handler.add_model(report["name"], [report])
                    
                    wandb_logger.collect_best_model_result(report["name"], report, 1)

        res_handler.save_outputs()
        
        logger.info("End experiment")
