"""
Entry point of Elliot: runs the experiment a configuration file describes.
"""

from typing import List, Optional

from elliot import __version__
from elliot.dataset import DataSetLoader
from elliot.evaluation.protocol import prepare_protocols
from elliot.hyperoptimization import run_fold, run_evaluation
from elliot.namespace import build_namespace
from elliot.result_handler import ResultHandler
from elliot.utils import logging as logging_project
from elliot.utils import wandb_logger
from elliot.utils.callback import CallbackManager
from elliot.utils.device import configure_device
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
            (e.g. `experiment.top_k=20`).
    """
    print(BANNER)
    logging_project.init()
    logger = logging_project.get_logger("__main__")

    config = build_namespace(config_path, config_overrides)
    device = configure_device(config)
    logger.info("Torch device selected", extra={"context": {"device": str(device)}})

    callbacks = CallbackManager(callbacks=callback_registry.get_all())

    with wandb_logger.tracking(config, config_path):
        logger.info("Start experiment")

        # Data: load and filter, split into folds, prepare their evaluation protocols
        loader = DataSetLoader(config=config)
        callbacks.trigger("on_data_loading_and_filtering", data=loader.dataframe)
        val_data, main_data = loader.build()
        callbacks.trigger("on_dataset_creation", val_dataset=val_data, main_dataset=main_data)
        prepare_protocols(config, val_data, main_data)

        res_handler = ResultHandler(config=config)

        for model_name, model_config in config.models.items():
            callbacks.trigger("on_model_start", model_name=model_name, model_config=model_config)
            logging_project.prepare_logger(model_name)
            fold_results, fold_trials = [], []

            # Every test fold, with its validation folds: train (tuning the hyperparameters
            # on the validation folds, if the model has a search space), then test
            for test_fold_index, (val, main) in enumerate(zip(val_data, main_data)):
                logger.info(f"Training begun for {model_name} on test fold {test_fold_index + 1}")
                outcome = run_fold(val, main, config, model_config, model_name, test_fold_index)
                callbacks.trigger("on_training_complete", model=outcome.best_model, results=outcome.results)

                logger.info(f"Evaluation begun for {model_name} on test fold {test_fold_index + 1}")
                eval_results = run_evaluation(main, config, outcome.best_model)
                callbacks.trigger("on_evaluation_complete", model=outcome.best_model, results=eval_results)

                results = {**outcome.results, **eval_results}
                fold_results.append(results)
                if outcome.trials is not None:
                    fold_trials.append(outcome.all_trial_results)

                logger.info(f"Loss:\t{results['loss']}")
                logger.info(f"Best Model params:\t{results['params']}")
                logger.info(f"Best Model results:\t{results['test_results']}")

            callbacks.trigger("on_model_complete", model_name=model_name, results=fold_results, trials=fold_trials)

            # The best test fold represents the model
            best_fold = res_handler.add_model(model_name, fold_results, fold_trials)
            wandb_logger.collect_best_model_result(model_name, fold_results[best_fold], best_fold + 1)
            loader.release_side_information(model_name)

        res_handler.save_outputs()
        logger.info("End experiment")
