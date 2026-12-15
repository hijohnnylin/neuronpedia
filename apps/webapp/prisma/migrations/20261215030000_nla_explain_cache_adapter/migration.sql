-- DropIndex
DROP INDEX "NlaExplainCache_textHash_numCompletionTokens_temperature_mo_key";

-- AlterTable
ALTER TABLE "NlaExplainCache" ADD COLUMN     "adapter" TEXT NOT NULL DEFAULT '';

-- CreateIndex
CREATE UNIQUE INDEX "NlaExplainCache_textHash_numCompletionTokens_temperature_mo_key" ON "NlaExplainCache"("textHash", "numCompletionTokens", "temperature", "modelId", "nlaSourceId", "sortedPositions", "adapter");
